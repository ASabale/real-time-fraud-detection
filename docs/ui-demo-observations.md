# UI Demo Observations (Live Run)

This document captures a real UI demo run of the fraud platform, including
the exact flow, observed metrics, and what each UI showed.

## Demo Goal

Show the current end-to-end capability in action across:

- Kafka ingestion
- Spark streaming inference
- MLflow model registry
- Prometheus + Grafana observability
- MinIO artifact/storage behavior

## Environment Snapshot

- Date: 2026-03-08
- Runtime: CPU-only
- Registered model: `fraud-ensemble` version `1` in `Production`
- Streaming mode: active with fallback file sink for outputs
  - Reason: Iceberg REST catalog writes currently fail bucket validation

## UI Endpoints Used

- Kafka UI: `http://localhost:8080`
- Spark UI: `http://localhost:8081`
- Jupyter: `http://localhost:8888`
- MLflow: `http://localhost:5000`
- MinIO: `http://localhost:9001`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`

All endpoints were reachable (`HTTP 200`) during the demo.

## Live Demo Procedure

1. Captured baseline Kafka offsets and Prometheus inference metrics.
2. Ran simulation producer burst:
   - `python producers/kafka_producer.py --mode simulation --data-path data/data_demo_clean.csv --delay 0.001`
   - Sent: `8000` events, Errors: `0`
3. Waited for stream processing.
4. Captured post-burst offsets + metrics.
5. Verified stream logs for batch scoring behavior.

## Baseline vs Post-Burst

### Kafka Offsets

Before burst:

- `traffic-data:0:8060`
- `traffic-data:1:7938`
- `traffic-data:2:8002`
- Total: `24000`

After burst:

- `traffic-data:0:10755`
- `traffic-data:1:10777`
- `traffic-data:2:10468`
- Total: `32000`

Observed delta: `+8000` (exactly matches producer send count).

### Prometheus Metrics

Before burst:

- `fraud_stream_rows_processed_total = 24000`
- `fraud_stream_rows_scored_total = 24000`
- `fraud_stream_scoring_errors_total = 0`
- `fraud_stream_last_batch_rows = 16000`
- `fraud_stream_last_batch_score_mean = 0.008997929692783142`

After burst:

- `fraud_stream_rows_processed_total = 32000`
- `fraud_stream_rows_scored_total = 32000`
- `fraud_stream_scoring_errors_total = 0`
- `fraud_stream_last_batch_rows = 7988`
- `fraud_stream_last_batch_score_mean = 0.00899799966369299`

Observed deltas:

- Processed: `+8000`
- Scored: `+8000`
- Errors: unchanged at `0`

## Stream Runtime Observations

From streaming process logs:

- Iceberg init fails at startup (`S3Exception: The specified bucket is not valid`).
- Pipeline automatically switches to fallback output mode.
- Fallback sink paths:
  - `/home/iceberg/warehouse/fallback/fraud_events`
  - `/home/iceberg/warehouse/fallback/fraud_predictions`
- Scoring confirmed by logs:
  - Batch 0: `8000` rows scored
  - Batch 1: `16000` rows scored
  - Batch 2: `12` rows scored
  - Batch 3: `7988` rows scored
- `fraud_stream_scoring_errors_total` remained `0` during this run.

## UI-by-UI What Viewer Sees

### Kafka UI

- `traffic-data` topic with 3 partitions.
- Offsets increase during burst and match producer throughput.

### Spark UI

- Active streaming application and micro-batch activity.
- Batch execution aligns with Kafka burst timing.

### MLflow

- Experiment contains training runs.
- Registered model exists and active stage is `Production`.

### Prometheus

- Live counters/gauges update after burst.
- Inference target is up (`up{job="fraud-inference"} = 1`).

### Grafana

- Dashboard panels backed by Prometheus reflect throughput and scoring.

### MinIO

- Buckets present for model/artifact storage.
- During this run, stream outputs landed in fallback parquet path due Iceberg issue.

## Current Capability (Validated)

- Data ingestion to Kafka: working
- Batch model training + registration to MLflow: working
- Live stream scoring with monitoring metrics: working
- Observability stack (Prometheus/Grafana): working
- Iceberg write path: currently degraded (fallback active)

## Recommended Next Step

Fix Iceberg REST + MinIO bucket compatibility so streaming predictions write to
Iceberg tables directly, then re-run this same demo checklist and compare
metrics/logs with fallback disabled.
