# Architecture

## Design Goals

- Keep the system CPU-first and reproducible on a single machine.
- Demonstrate production patterns: contracts, temporal validation, model registry, and monitoring.
- Preserve cloud portability via containerized workloads and Kubernetes scaffolding.

## System Context

```mermaid
flowchart LR
  dataSource[HistoricalAndSimulationCSV] --> producer[KafkaProducer]
  producer --> kafka[KafkaTopic_traffic_data]
  kafka --> inference[SparkStreamingInference]
  inference --> events[Iceberg_db_fraud_events]
  inference --> predictions[Iceberg_db_fraud_predictions]
  events --> training[BatchTrainingPipeline]
  training --> mlflow[MLflowModelRegistry]
  mlflow --> inference
  training --> metrics[Iceberg_db_model_metrics]
  analyst[AnalystOrDataScientist] --> dashboards[GrafanaAndKafkaUIAndMLflowUI]
  dashboards --> inference
  dashboards --> training
```

## Deployment Topology (Compose)

```mermaid
flowchart TD
  subgraph dataplane [DataPlane]
    kafka[Kafka]
    spark[SparkIcebergContainer]
    rest[IcebergRestCatalog]
    minio[MinIO]
    postgres[Postgres]
    mlflow[MLflow]
  end

  subgraph observability [Observability]
    prometheus[Prometheus]
    grafana[Grafana]
  end

  kafka --> spark
  spark --> rest
  rest --> minio
  mlflow --> postgres
  spark --> mlflow
  spark --> minio
  prometheus --> spark
  grafana --> prometheus
```

## Runtime Notes

- Data contracts are enforced in both batch and stream paths.
- Temporal split and fairness reporting are part of the training path.
- Runtime is CPU-only.

## Service Inventory

| Service | Responsibility | External Port |
|---|---|---|
| `kafka` | Event broker (`traffic-data`) | `9094` |
| `kafka-ui` | Kafka inspection UI | `8080` |
| `spark-iceberg` | Batch + streaming runtime | `8888`, `8081`, `18080`, `9108` |
| `rest` | Iceberg REST catalog | `8181` |
| `minio` | S3-compatible data/artifact storage | `9000`, `9001` |
| `postgres` | MLflow backend metadata store | `5433` (host default in local setup) |
| `mlflow` | Experiment tracking + model registry | `5000` |
| `prometheus` | Metrics scraping + alerting | `9090` |
| `grafana` | Dashboard and alert visualization | `3000` |

For schema details, see [Data Dictionary](data-dictionary.md).
