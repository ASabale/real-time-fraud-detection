# Setup Guide

This guide sets up the platform for a full CPU-based demo (training + streaming + observability).

## Prerequisites

| Requirement | Minimum | Why |
|---|---|---|
| Docker Desktop | latest stable | Compose orchestration |
| Docker RAM | 8 GB+ | Spark + training workloads |
| Python | 3.10+ | Host-side producer/admin tools |
| pip | 22+ | Python dependency install |

## Setup Flow

```mermaid
flowchart TD
  clone[CloneRepo] --> env[CopyEnvTemplate]
  env --> build[ComposeBuildAndStart]
  build --> verify[VerifyServices]
  verify --> train[RunBatchTraining]
  train --> stream[StartStreamingInference]
  stream --> simulate[SendSimulationTraffic]
  simulate --> observe[ValidateMetricsAndTables]
```

## 1) Clone and Configure

```bash
git clone <repository-url>
cd "Project X"
cp .env.example .env
```

Recommended `.env` checks:

- `POSTGRES_PORT=5433` if local `5432` is already occupied
- `TRAIN_MONTHS`, `VAL_MONTHS`, `DEV_TEST_MONTHS`, `TEST_MONTHS` for temporal training windows
- `TARGET_PRECISION` for ensemble decision threshold calibration

## 2) Build and Start Services

```bash
docker compose up -d --build
docker compose ps
```

## 3) Verify Endpoints

| Service | URL |
|---|---|
| Kafka UI | `http://localhost:8080` |
| Spark UI | `http://localhost:8081` |
| Jupyter | `http://localhost:8888` |
| MLflow | `http://localhost:5000` |
| MinIO | `http://localhost:9001` |
| Prometheus | `http://localhost:9090` |
| Grafana | `http://localhost:3000` |

## 4) Install Host Tooling

```bash
python -m pip install -r requirements.txt
```

## 5) Produce Historical Data and Train

```bash
python producers/kafka_producer.py --mode historical --data-path data/data.csv --delay 0.001
docker exec -it spark-iceberg python /home/iceberg/pipelines/batch/run_training.py
```

## 6) Start Streaming Inference

```bash
docker exec -it spark-iceberg spark-submit /home/iceberg/pipelines/realtime/inference_consumer.py
```

## 7) Send Unlabeled Simulation Traffic

```bash
python producers/kafka_producer.py --mode simulation --data-path data/data.csv --delay 0.1
```

## 8) Validate Demo Health

Check:

- `fraud_stream_rows_scored_total` increases
- `fraud_stream_scoring_errors_total` remains stable
- `db.fraud_predictions` row count grows

## Stop and Cleanup

```bash
docker compose down
docker compose down -v
```

## Troubleshooting Matrix

| Symptom | Likely Cause | First Actions |
|---|---|---|
| Producer cannot connect | Kafka not healthy or wrong bootstrap port | `docker compose ps kafka`, verify `localhost:9094` |
| Training fails to register model | MLflow or Postgres issues | `docker compose ps mlflow postgres`, inspect logs |
| Inference not scoring rows | Stream job down or no incoming messages | check Spark UI and producer process |
| Contract violation alerts | Upstream schema/range drift | inspect stream logs, verify event payload contract |
| Grafana empty panels | Prometheus scrape issue | check `prometheus.yml` target health |

