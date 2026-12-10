# Production Readiness Runbook

Operational checklist for demoing this repository as a production-style fraud platform.

## Readiness Overview

```mermaid
flowchart LR
  infra[InfrastructureReadiness] --> data[DataQualityReadiness]
  data --> model[ModelLifecycleReadiness]
  model --> observe[ObservabilityReadiness]
  observe --> release[ReleaseDecision]
```

## 1) Pre-Flight Checklist

### Infrastructure

- Kafka healthy
- Spark runtime healthy
- MLflow reachable
- MinIO and Postgres reachable

### Observability

- Prometheus target `spark-iceberg:9108` is `UP`
- Grafana dashboard `Fraud Stream Observability` loaded
- Alerts from `monitoring/prometheus/alerts.yml` active

### Data and model controls

- Batch contract validation succeeds
- Stream contract violations at or near zero
- Last successful MLflow training run exists
- Production model version assigned

### Security and config

- No real credentials in git-tracked files
- Secrets provided by environment or secret manager

## 2) Demo Execution Path

```mermaid
sequenceDiagram
  participant Operator as Operator
  participant Infra as ComposeOrK8s
  participant Producer as KafkaProducer
  participant Trainer as BatchTrainer
  participant Registry as MLflow
  participant Stream as InferenceConsumer
  participant Monitor as PromAndGrafana

  Operator->>Infra: Start platform
  Operator->>Producer: Produce historical data
  Operator->>Trainer: Run training
  Trainer->>Registry: Register challenger
  Registry-->>Trainer: Promotion decision
  Operator->>Stream: Start inference
  Operator->>Producer: Produce simulation events
  Stream->>Monitor: Emit metrics
  Operator->>Monitor: Validate SLOs
```

## 3) Initial SLO Targets

- Throughput: `>= 500 rows/s` for sustained 5 minutes
- Latency: p95 micro-batch duration `< 10s`
- Reliability: no sustained scoring errors over 30 minutes
- Data quality: contract violation rate `< 0.1% batches`

## 4) Rollback Playbooks

### Model rollback

1. Select previous stable version from MLflow.
2. Transition that version to `Production`.
3. Restart inference workload.
4. Validate prediction quality and metrics stabilization.

### Kubernetes rollback

```bash
kubectl rollout undo deployment/inference -n fraud-platform
kubectl rollout undo deployment/mlflow -n fraud-platform
```

### Compose rollback

```bash
docker compose down
docker compose up -d --build
```


## 5) Incident Response Matrix

| Incident | Signal | Response |
|---|---|---|
| Contract spike | `FraudStreamContractViolations` | inspect payloads, enforce strict mode, isolate producer drift |
| Scoring errors | `FraudStreamScoringErrors` | inspect inference logs, validate model artifact and feature schema |
| No scoring | `FraudStreamNoScoringActivity` | validate producer activity, stream query state, checkpoint IO |
| Throughput drop | low `rows_scored_rate` | inspect Kafka lag, batch duration, and resource saturation |

## 6) Verification Commands

```bash
pytest tests/unit -q
pytest tests/integration -q
RUN_E2E=1 pytest tests/e2e/test_stream_smoke.py -q
python loadtest/kafka_load_test.py --rows 50000 --concurrency 4
python loadtest/validate_predictions.py --min-rows 1
```

## 7) Exit Criteria for Demo Day

- All pre-flight checks pass.
- Training completes and registry promotion logic runs.
- Streaming scores simulation traffic continuously.
- Dashboard shows healthy throughput/latency/error profile.
- Runbook rollback steps are tested and documented.

