**TritonScale: End-to-End GPU Autoscaling Dynamic workload management using Docker, K8s, and Prometheus.**

![](docs/images/triton-server-hpa_architecture.jpg?raw=true)


## 1\. Prerequisites & Installation

### 1.1 NVIDIA Container Toolkit

Install the toolkit to enable GPU support for Docker containers on your host machine.

```bash
# Add NVIDIA's GPG key
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg

# Add the repository
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# Enable experimental features & install
sed -i -e '/experimental/ s/^#//g' /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update && sudo apt-get install -y nvidia-container-toolkit
```

**Verify Installation:**

```bash
docker run --rm --gpus all nvidia/cuda:12.2.0-devel-ubuntu22.04 nvidia-smi
```

### 1.2 Kubernetes (Minikube)

We will use Minikube with GPU driver support and volume mounting enabled.

```bash
# Install Minikube
curl -LO https://github.com/kubernetes/minikube/releases/latest/download/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube && rm minikube-linux-amd64

# Start Minikube (Enable GPU & Mount Model Directory)
minikube start --driver docker --container-runtime docker --gpus all --force --mount --mount-string="/mnt/triton_models:/mnt/triton_models"
```

### 1.3 Kubectl & Helm

Install the necessary orchestration tools.

```bash
# Install Kubectl
curl -LO "https://dl.k8s.io/release/$(curl -L -s https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
sudo install -o root -g root -m 0755 kubectl /usr/local/bin/kubectl

# Install Helm
curl -fsSL -o get_helm.sh https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3
chmod 700 get_helm.sh
./get_helm.sh
```

### 1.4 NVIDIA GPU Operator

The GPU Operator manages NVIDIA software components on Kubernetes.

```bash
helm repo add nvidia https://nvidia.github.io/gpu-operator
helm repo update

# Install with Time-Slicing config enabled
helm install gpu-operator nvidia/gpu-operator \
  --namespace default \
  --set operator.defaultRuntime=docker \
  --set toolkit.enabled=true \
  --set devicePlugin.config.name=time-slicing-config
```

#### Configure Time Slicing

Create and apply the time-slicing configuration to allow sharing of GPUs.

**`time-slicing-config.yaml`**

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: time-slicing-config
  namespace: default
data:
  default: |-
    version: v1
    sharing:
      timeSlicing:
        resources:
        - name: nvidia.com/gpu
          replicas: 10
```

Apply the config and patch the cluster policy:

```bash
kubectl apply -f time-slicing-config.yaml
kubectl patch clusterpolicy cluster-policy \
  --type merge \
  -p '{"spec": {"devicePlugin": {"config": {"name": "time-slicing-config", "default": "default"}}}}'
```

> **Note:** Restart the `nvidia-device-plugin` pod after applying these changes to ensure the configuration takes effect.

**Verify GPU Access:**
Create a test pod `cuda-test-pod.yaml`:

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: gpu-test
spec:
  containers:
  - name: cuda-container
    image: nvidia/cuda:12.2.0-devel-ubuntu22.04
    command: ["sleep", "infinity"]
    resources:
      limits:
        nvidia.com/gpu: 1
  restartPolicy: Never
```

```bash
kubectl apply -f cuda-test-pod.yaml
kubectl exec -it gpu-test -- nvidia-smi
```

-----

## 2\. Model Preparation (YOLOv7)

We will download, export, and optimize the YOLOv7-tiny model for inference.

1.  **Download Model:**

    ```bash
    wget https://github.com/WongKinYiu/yolov7/releases/download/v0.1/yolov7-tiny.pt
    ```

2.  **Export to ONNX:**

    ```bash
    # Requires export.py from https://github.com/WongKinYiu/yolov7
    python3 export.py --weights ./yolov7-tiny.pt --grid --end2end --dynamic-batch --simplify --topk-all 100 --iou-thres 0.65 --conf-thres 0.35 --img-size 640 640
    ```

3.  **Optimize with TensorRT:**

    ```bash
    docker pull nvcr.io/nvidia/tensorrt:23.09-py3
    docker run --rm -it --gpus all nvcr.io/nvidia/tensorrt:23.09-py3

    # Copy ONNX to container (replace <container_id>)
    docker cp ./yolov7-tiny.onnx <container_id>:/home

    # Run trtexec
    /usr/src/tensorrt/bin/trtexec --onnx=./yolov7-tiny.onnx \
      --minShapes=images:1x3x640x640 \
      --optShapes=images:8x3x640x640 \
      --maxShapes=images:8x3x640x640 \
      --fp16 --workspace=4096 \
      --saveEngine=yolov7-fp16-1x8x8.engine --timingCacheFile=timing.cache
    ```

4.  **Organize Model Repository:**

    ```bash
    mkdir -p /mnt/triton_models/yolov7tiny/1/
    mv yolov7-fp16-1x8x8.engine /mnt/triton_models/yolov7tiny/1/model.plan
    ```

-----

## 3\. Deploying Triton Inference Server

### 3.1 Deployment Manifest

Create `triton-deployment.yaml`:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: triton-inference-server
  labels:
    app: triton-inference-server
spec:
  replicas: 1
  selector:
    matchLabels:
      app: triton-inference-server
  template:
    metadata:
      labels:
        app: triton-inference-server
    spec:
      containers:
      - name: triton-inference-server
        image: nvcr.io/nvidia/tritonserver:23.09-py3
        args:
          - "tritonserver"
          - "--model-repository=/mnt/triton_models"
          - "--log-verbose=1"
        ports:
          - containerPort: 8000
          - containerPort: 8001
          - containerPort: 8002
        resources:
          limits:
            nvidia.com/gpu: 1
        volumeMounts:
          - name: model-repository
            mountPath: /mnt/triton_models
      volumes:
        - name: model-repository
          hostPath:
            path: /mnt/triton_models
            type: Directory
```

### 3.2 Service Manifest

Create `triton-service.yaml`:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: triton-service
  labels:
    app: triton-inference-server
spec:
  selector:
    app: triton-inference-server
  ports:
  - name: http
    protocol: TCP
    port: 8000
    targetPort: 8000
    nodePort: 30001
  - name: grpc
    protocol: TCP
    port: 8001
    targetPort: 8001
    nodePort: 30002
  - name: metrics
    protocol: TCP
    port: 8002
    targetPort: 8002
    nodePort: 30003
  type: NodePort
```

### 3.3 Apply & Test

```bash
kubectl apply -f triton-deployment.yaml
kubectl apply -f triton-service.yaml

# Forward port for local access
kubectl port-forward svc/triton-service 8000:8000 &
```

**Validate Model Loading:**

```bash
curl -X GET http://localhost:8000/v2/models/yolov7tiny
```

-----

## 4\. Observability & Scaling (HPA)

We will use **DCGM** to export GPU metrics, **Prometheus** to scrape them, and the **Prometheus Adapter** to expose them to the Kubernetes Custom Metrics API for HPA.

### 4.1 Install DCGM (Host & Exporter)

**On Host:**

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/cuda-keyring_1.0-1_all.deb
sudo dpkg -i cuda-keyring_1.0-1_all.deb
sudo add-apt-repository "deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/ /"
sudo apt-get update && sudo apt-get install -y datacenter-gpu-manager
sudo systemctl --now enable nvidia-dcgm
```

**Deploy Exporter to K8s:**

```bash
helm repo add gpu-helm-charts https://nvidia.github.io/dcgm-exporter/helm-charts
helm repo update
helm install --generate-name gpu-helm-charts/dcgm-exporter
kubectl create -f https://raw.githubusercontent.com/NVIDIA/dcgm-exporter/master/dcgm-exporter.yaml
```

**Verify Metrics:**

```bash
# Get pod name and port forward
NAME=$(kubectl get pods -l "app.kubernetes.io/name=dcgm-exporter" -o "jsonpath={ .items[0].metadata.name}")
kubectl port-forward $NAME 8080:9400 &

# Check raw metrics
curl -sL http://127.0.0.1:8080/metrics
```

### 4.2 Prometheus & Adapter

Set up the monitoring stack.

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm search repo kube-prometheus

# Generate default values
helm inspect values prometheus-community/kube-prometheus-stack > /tmp/kube-prometheus-stack.values

# IMPORTANT: Edit /tmp/kube-prometheus-stack.values to scrape DCGM metrics
# (Ensure you use the provided custom configuration file referenced in project docs)

# Install Prometheus Stack
helm install prometheus-community/kube-prometheus-stack \
   --create-namespace --namespace prometheus \
   --generate-name \
   --values /tmp/kube-prometheus-stack.values

# Install Adapter
helm install prometheus-adapter prometheus-community/prometheus-adapter \
   --namespace prometheus \
   --set rbac.create=true \
   --set prometheus.url=http://kube-prometheus-stack-1744-prometheus.prometheus.svc \
   --set prometheus.port=9090
```

### 4.3 Configure HPA

Create `hpa_gpu.yaml` to scale based on `DCGM_FI_DEV_GPU_UTIL`.

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: triton-hpa
  namespace: default
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: triton-inference-server
  minReplicas: 1
  maxReplicas: 2
  metrics:
  - type: Object
    object:
      metric:
        name: DCGM_FI_DEV_GPU_UTIL
      describedObject:
        kind: Service
        name: dcgm-exporter-1744216530 # Replace with your actual service name
      target:
        type: Value
        value: '2' # Target metric value (e.g., 2%)
```

```bash
kubectl apply -f hpa_gpu.yaml
```

-----

## 5\. Verification

### 5.1 Simulate Load

Run an inference script to generate GPU load.

```bash
python3 inference.py
# Monitor GPU usage in separate terminal
watch -n 1 nvidia-smi
```

### 5.2 Check Scaling Results

Monitor the HPA status to see it picking up the custom metric and scaling the replicas.

```bash
kubectl get hpa triton-hpa
```

**Scaling Visualization:**
![](docs/images/result.jpg?raw=true)


-----

## References

  * [NVIDIA NLP Scaling Documentation](https://docs.nvidia.com/ai-enterprise/deployment/natural-language-processing/latest/scaling.html)
  * [Kubernetes Horizontal Pod Autoscaler](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)
  * [YOLOv7 Repository](https://github.com/WongKinYiu/yolov7)

