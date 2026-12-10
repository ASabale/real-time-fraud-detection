# Kafka Topics

## Topic Inventory

| Topic | Status | Purpose | Producer | Consumer |
|---|---|---|---|---|
| `traffic-data` | Active | Main fraud event stream | `producers/kafka_producer.py` | `pipelines/realtime/inference_consumer.py` |
| `raw-data` | Legacy | Historical experimental topic | archived | archived |
| `demo-topic` | Legacy | Early testing topic | archived | archived |

Only `traffic-data` is part of the current platform path.

## Topic Topology

```mermaid
flowchart LR
  hostProducer[KafkaProducer_Host] --> topic[KafkaTopic_traffic_data]
  topic --> streamConsumer[InferenceConsumer_Spark]
  streamConsumer --> rawTable[Iceberg_db_fraud_events]
  streamConsumer --> predTable[Iceberg_db_fraud_predictions]
```

## Event Modes

- `historical`: includes `fraud_bool` label.
- `simulation`: omits `fraud_bool` for unlabeled inference.

## Message Contract

### Historical mode (labeled)

- Includes all 32 dataset fields.
- Includes `fraud_bool` ground truth label.

### Simulation mode (unlabeled)

- Omits `fraud_bool`.
- Used to mimic online inference where labels are delayed.

## Reliability Model

```mermaid
sequenceDiagram
  participant Producer as Producer
  participant Broker as KafkaBroker
  participant Consumer as SparkStream
  participant Checkpoint as SparkCheckpoint

  Producer->>Broker: produce event (acks=all)
  Consumer->>Broker: read micro-batch
  Consumer->>Checkpoint: commit offsets after successful write
  Checkpoint-->>Consumer: recoverable progress state
```

## Recommended `traffic-data` Settings

| Setting | Recommended Value | Why |
|---|---|---|
| Partitions | `3` | Parallel micro-batch ingestion |
| Replication factor | `1` (local) | Single-node dev setup |
| Retention | `7d` | Replay and debugging |
| Cleanup policy | `delete` | Bounded topic size |

## Operational Commands

Create topic:

```bash
python admin/kafka_admin.py --bootstrap localhost:9094 create --topic traffic-data --partitions 3 --replication 1
```

List topics:

```bash
python admin/kafka_admin.py --bootstrap localhost:9094 list
```

Inspect from container:

```bash
docker exec -it kafka kafka-topics.sh --bootstrap-server localhost:9092 --list
```

## Throughput and Backpressure Considerations

Monitor:

- Kafka lag
- `fraud_stream_rows_scored_total`
- `fraud_stream_batch_duration_seconds`
- scoring errors and contract violations counters
