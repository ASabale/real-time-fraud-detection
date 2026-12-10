# Project X Kubernetes Deployment

Cloud-targeted deployment scaffold for application workloads.

## Runtime Intent

```mermaid
flowchart LR
  managed[ManagedCloudServices] --> kafka[KafkaService]
  managed --> storage[ObjectStorage]
  managed --> db[PostgresService]
  app[ProjectXWorkloads] --> inference[InferenceDeployment]
  app --> training[TrainingCronJob]
  app --> mlflow[MLflowDeployment]
  inference --> kafka
  inference --> storage
  training --> storage
  mlflow --> db
```

## Base Manifest Flow

```bash
kubectl apply -f deploy/k8s/base/namespace.yaml
kubectl apply -f deploy/k8s/base/configmap.yaml
kubectl apply -f deploy/k8s/base/secret.example.yaml
kubectl apply -f deploy/k8s/base/mlflow-deployment.yaml
kubectl apply -f deploy/k8s/base/mlflow-service.yaml
kubectl apply -f deploy/k8s/base/inference-deployment.yaml
kubectl apply -f deploy/k8s/base/training-cronjob.yaml
```

## Helm Flow

```bash
helm upgrade --install projectx deploy/k8s/helm/projectx -n fraud-platform --create-namespace
```

## Hardening Checklist

- Replace `secret.example.yaml` with real secret source.
- Add resource requests/limits for all workloads.
- Add liveness/readiness probes for inference and MLflow.
- Add HPA for inference deployment.
- Add PodDisruptionBudget for critical workloads.
- Add NetworkPolicy and ingress controls.
- Configure TLS for external MLflow/Grafana exposure.

## CPU-Based Guidance

Current chart and manifests assume CPU execution only.

