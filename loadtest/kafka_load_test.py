"""
Kafka load test utility for Project X.

Usage:
  python loadtest/kafka_load_test.py --data-path data/data.csv --rows 200000 --concurrency 4
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer


def build_producer(bootstrap: str) -> Producer:
    return Producer(
        {
            "bootstrap.servers": bootstrap,
            "acks": "all",
            "linger.ms": 5,
            "batch.size": 32768,
            "compression.type": "lz4",
        }
    )


def worker_thread(
    thread_id: int,
    records: list[dict],
    topic: str,
    bootstrap: str,
    stats: dict,
):
    producer = build_producer(bootstrap)
    sent = 0
    for rec in records:
        producer.produce(topic, json.dumps(rec).encode("utf-8"))
        sent += 1
        if sent % 5000 == 0:
            producer.poll(0)
    producer.flush()
    stats[thread_id] = sent


def main():
    parser = argparse.ArgumentParser(description="Kafka load testing for fraud stream")
    parser.add_argument("--data-path", default="data/data.csv")
    parser.add_argument("--topic", default="traffic-data")
    parser.add_argument("--bootstrap", default="localhost:9094")
    parser.add_argument("--rows", type=int, default=100000)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    path = Path(args.data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data path not found: {path}")

    df = pd.read_csv(path, nrows=args.rows)
    records = df.to_dict(orient="records")

    partitions: list[list[dict]] = [[] for _ in range(args.concurrency)]
    for idx, rec in enumerate(records):
        partitions[idx % args.concurrency].append(rec)

    stats: dict[int, int] = {}
    threads = []
    start = time.time()
    for i in range(args.concurrency):
        thread = threading.Thread(
            target=worker_thread,
            args=(i, partitions[i], args.topic, args.bootstrap, stats),
            daemon=True,
        )
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()
    elapsed = time.time() - start
    total = sum(stats.values())
    throughput = total / elapsed if elapsed > 0 else 0.0

    print(f"rows_sent={total}")
    print(f"elapsed_seconds={elapsed:.2f}")
    print(f"rows_per_second={throughput:.2f}")


if __name__ == "__main__":
    main()

