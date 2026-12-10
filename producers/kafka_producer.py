"""
Kafka Producer for Fraud Detection Platform
============================================
Reads labeled CSV data and publishes each row as a JSON message to Kafka.

Supports two modes:
  - historical: Sends all rows with fraud_bool labels intact (for initial Iceberg load + training)
  - simulation: Strips fraud_bool to simulate real-world unlabeled events (for live demo)

Usage:
  python kafka_producer.py                          # Default: historical mode
  python kafka_producer.py --mode simulation        # Simulation mode (strips labels)
  python kafka_producer.py --data-path custom.csv   # Custom data file
"""

import os
import sys
import time
import json
import signal
import argparse
import logging

import pandas as pd
from confluent_kafka import Producer, KafkaError

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
_shutdown = False


def _signal_handler(signum, frame):
    global _shutdown
    logger.info("Shutdown signal received. Finishing current batch...")
    _shutdown = True


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)

# ---------------------------------------------------------------------------
# Configuration (environment variables with sensible defaults)
# ---------------------------------------------------------------------------
KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_EXTERNAL", "localhost:9094")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "traffic-data")
DATA_FILE_PATH = os.getenv("DATA_FILE_PATH", "data/data.csv")
SEND_DELAY = float(os.getenv("PRODUCER_SEND_DELAY", "0.01"))  # seconds between messages


# ---------------------------------------------------------------------------
# Delivery callback
# ---------------------------------------------------------------------------
def delivery_report(err, msg):
    """Called once per message to indicate delivery result."""
    if err is not None:
        logger.error("Delivery failed for topic %s: %s", msg.topic(), err)
    else:
        logger.debug(
            "Delivered to %s [partition %d] @ offset %d",
            msg.topic(),
            msg.partition(),
            msg.offset(),
        )


# ---------------------------------------------------------------------------
# Main producer logic
# ---------------------------------------------------------------------------
def run_producer(data_path: str, mode: str, topic: str, bootstrap: str, delay: float):
    """
    Read CSV and stream rows to Kafka.

    Parameters
    ----------
    data_path : str
        Path to the CSV file with labeled fraud data.
    mode : str
        'historical' keeps fraud_bool; 'simulation' strips it.
    topic : str
        Kafka topic to produce to.
    bootstrap : str
        Kafka bootstrap server address.
    delay : float
        Seconds to sleep between messages (throttle).
    """
    # --- Validate data file ---
    if not os.path.isfile(data_path):
        logger.error("Data file not found: %s", data_path)
        sys.exit(1)

    logger.info("Loading data from %s ...", data_path)
    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        logger.error("Failed to read CSV: %s", exc)
        sys.exit(1)

    logger.info(
        "Loaded %d rows x %d columns. Mode: %s", len(df), len(df.columns), mode
    )

    # --- Validate expected columns ---
    if "fraud_bool" not in df.columns:
        logger.error("CSV is missing required column 'fraud_bool'.")
        sys.exit(1)

    # --- Configure Kafka producer ---
    conf = {
        "bootstrap.servers": bootstrap,
        "client.id": "fraud-producer",
        "acks": "all",
    }
    producer = Producer(conf)

    # --- Produce messages ---
    sent = 0
    errors = 0

    for index, row in df.iterrows():
        if _shutdown:
            logger.info("Shutdown requested. Stopping after %d messages.", sent)
            break

        message = row.to_dict()

        # In simulation mode, remove the ground truth label
        if mode == "simulation":
            message.pop("fraud_bool", None)

        try:
            json_value = json.dumps(message)
            producer.produce(
                topic,
                value=json_value.encode("utf-8"),
                callback=delivery_report,
            )
            producer.poll(0)
            sent += 1
        except BufferError:
            logger.warning("Producer queue full. Flushing...")
            producer.flush()
            producer.produce(
                topic,
                value=json_value.encode("utf-8"),
                callback=delivery_report,
            )
            sent += 1
        except Exception as exc:
            logger.error("Failed to produce row %d: %s", index, exc)
            errors += 1

        if delay > 0:
            time.sleep(delay)

        # Progress logging every 10 000 messages
        if sent % 10_000 == 0 and sent > 0:
            logger.info("Progress: %d / %d messages sent", sent, len(df))

    # --- Flush remaining messages ---
    logger.info("Flushing remaining messages...")
    producer.flush()
    logger.info(
        "Done. Sent: %d | Errors: %d | Total rows: %d", sent, errors, len(df)
    )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Kafka producer for the Fraud Detection Platform"
    )
    parser.add_argument(
        "--mode",
        choices=["historical", "simulation"],
        default="historical",
        help="'historical' sends labeled data; 'simulation' strips fraud_bool (default: historical)",
    )
    parser.add_argument(
        "--data-path",
        default=DATA_FILE_PATH,
        help=f"Path to the CSV data file (default: {DATA_FILE_PATH})",
    )
    parser.add_argument(
        "--topic",
        default=KAFKA_TOPIC,
        help=f"Kafka topic name (default: {KAFKA_TOPIC})",
    )
    parser.add_argument(
        "--bootstrap",
        default=KAFKA_BOOTSTRAP,
        help=f"Kafka bootstrap server (default: {KAFKA_BOOTSTRAP})",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=SEND_DELAY,
        help=f"Delay between messages in seconds (default: {SEND_DELAY})",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_producer(
        data_path=args.data_path,
        mode=args.mode,
        topic=args.topic,
        bootstrap=args.bootstrap,
        delay=args.delay,
    )
