"""
Kafka Admin Utility
=====================
Provides topic management operations for the fraud detection platform.
Consolidated from the Java AdminApp and KafkaAdminManager.

Usage:
  python kafka_admin.py list
  python kafka_admin.py create --topic traffic-data --partitions 3 --replication 1
  python kafka_admin.py delete --topic demo-topic
"""

import os
import sys
import argparse
import logging

from confluent_kafka.admin import AdminClient, NewTopic

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_EXTERNAL", "localhost:9094")


def get_admin_client(bootstrap: str) -> AdminClient:
    """Create and return a Kafka AdminClient."""
    return AdminClient({"bootstrap.servers": bootstrap})


def list_topics(bootstrap: str):
    """List all Kafka topics."""
    admin = get_admin_client(bootstrap)
    metadata = admin.list_topics(timeout=10)

    logger.info("Topics on %s:", bootstrap)
    for topic_name, topic_metadata in sorted(metadata.topics.items()):
        partitions = len(topic_metadata.partitions)
        logger.info("  %s (%d partitions)", topic_name, partitions)


def create_topic(bootstrap: str, topic: str, partitions: int, replication: int):
    """Create a Kafka topic."""
    admin = get_admin_client(bootstrap)
    new_topic = NewTopic(topic, num_partitions=partitions, replication_factor=replication)

    futures = admin.create_topics([new_topic])
    for t, future in futures.items():
        try:
            future.result()
            logger.info("Topic '%s' created successfully.", t)
        except Exception as e:
            logger.error("Failed to create topic '%s': %s", t, e)


def delete_topic(bootstrap: str, topic: str):
    """Delete a Kafka topic."""
    admin = get_admin_client(bootstrap)
    futures = admin.delete_topics([topic])

    for t, future in futures.items():
        try:
            future.result()
            logger.info("Topic '%s' deleted successfully.", t)
        except Exception as e:
            logger.error("Failed to delete topic '%s': %s", t, e)


def main():
    parser = argparse.ArgumentParser(description="Kafka topic management utility")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # list
    subparsers.add_parser("list", help="List all topics")

    # create
    create_parser = subparsers.add_parser("create", help="Create a topic")
    create_parser.add_argument("--topic", required=True, help="Topic name")
    create_parser.add_argument("--partitions", type=int, default=3, help="Number of partitions")
    create_parser.add_argument("--replication", type=int, default=1, help="Replication factor")

    # delete
    delete_parser = subparsers.add_parser("delete", help="Delete a topic")
    delete_parser.add_argument("--topic", required=True, help="Topic name")

    parser.add_argument("--bootstrap", default=KAFKA_BOOTSTRAP, help="Kafka bootstrap server")

    args = parser.parse_args()

    if args.command == "list":
        list_topics(args.bootstrap)
    elif args.command == "create":
        create_topic(args.bootstrap, args.topic, args.partitions, args.replication)
    elif args.command == "delete":
        delete_topic(args.bootstrap, args.topic)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
