# Real-Time Fraud Detection Platform

CPU-first, end-to-end fraud platform for streaming inference, temporal model training, model governance, and observability.

> This project is currently **CPU-based** (no GPU runtime required or configured).

## At A Glance

```mermaid
flowchart LR
  producer[CSVProducer] --> kafka[Kafka_traffic_data]
  kafka --> stream[SparkStreamingInference]
  stream --> rawEvents[Iceberg_db_fraud_events]
  stream --> predEvents[Iceberg_db_fraud_predictions]
  rawEvents --> trainer[BatchTrainingPipeline]
  trainer --> mlflow[MLflowRegistry]
  mlflow --> stream
  trainer --> modelMetrics[Iceberg_db_model_metrics]
  stream --> monitor[PrometheusAndGrafana]
  trainer --> monitor
```

## What This Repository Demonstrates

- Real-time ingestion and scoring with Kafka + Spark Structured Streaming.
- Temporal, leakage-aware model training and validation.
- Ensemble fraud scoring (XGBoost + autoencoder + meta-learner).
- Champion/challenger lifecycle with MLflow.
- Data contracts, fairness slices, and production-style observability.
- Local development via Compose plus cloud-targeted Kubernetes scaffolding.

## Runtime Profile

CPU-only runtime for now (no GPU runtime configured).

## Quick Start

### Prerequisites

- Docker Desktop + Compose v2
- Python 3.10+ and `pip`
- At least 8 GB Docker memory

### Bootstrap

```bash
git clone <repository-url>
cd "Project X"
cp .env.example .env
docker compose up -d --build
docker compose ps
```

### Core Demo Flow

```mermaid
sequenceDiagram
  participant Host as HostMachine
  participant Kafka as Kafka
  participant Spark as SparkInference
  participant Iceberg as IcebergTables
  participant Train as BatchTraining
  participant Reg as MLflowRegistry

  Host->>Kafka: Produce historical labeled events
  Host->>Train: Run batch training job
  Train->>Reg: Register challenger model
  Reg-->>Train: Champion decision
  Host->>Spark: Start inference consumer
  Spark->>Reg: Load production model
  Host->>Kafka: Produce simulation unlabeled events
  Kafka->>Spark: Stream micro-batches
  Spark->>Iceberg: Write raw and prediction tables
```

Use:

```bash
python -m pip install -r requirements.txt
python producers/kafka_producer.py --mode historical --data-path data/data.csv --delay 0.001
docker exec -it spark-iceberg python /home/iceberg/pipelines/batch/run_training.py
docker exec -it spark-iceberg spark-submit /home/iceberg/pipelines/realtime/inference_consumer.py
python producers/kafka_producer.py --mode simulation --data-path data/data.csv --delay 0.1
```

### Scale Spark Runtime Containers

```bash
docker compose up -d --scale spark-runtime=2 spark-runtime
docker compose ps spark-runtime
```

## Service Endpoints

| Service | URL | Notes |
|---|---|---|
| Kafka UI | `http://localhost:8080` | Topic inspection |
| Spark UI | `http://localhost:8081` | Streaming job health |
| Jupyter | `http://localhost:8888` | Notebook exploration |
| MLflow | `http://localhost:5000` | Runs + model registry |
| MinIO Console | `http://localhost:9001` | `admin` / `password` |
| Prometheus | `http://localhost:9090` | Metrics and alerts |
| Grafana | `http://localhost:3000` | Dashboard: Fraud Stream Observability |

## Documentation Index

- [Architecture](docs/architecture.md)
- [Setup Guide](docs/setup-guide.md)
- [ML Pipeline](docs/ml-pipeline.md)
- [Kafka Topics](docs/kafka-topics.md)
- [Data Dictionary](docs/data-dictionary.md)
- [Production Readiness Runbook](docs/production-readiness.md)
- [Kubernetes Deployment Notes](deploy/k8s/README.md)
