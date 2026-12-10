"""
Validate that the stream writes prediction rows to Iceberg.

This script executes a Spark SQL query inside the running spark container.
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description="Validate prediction table activity")
    parser.add_argument("--container", default="spark-iceberg")
    parser.add_argument("--table", default="db.fraud_predictions")
    parser.add_argument("--min-rows", type=int, default=1)
    args = parser.parse_args()

    python_snippet = (
        "from pyspark.sql import SparkSession;"
        "spark=SparkSession.builder.appName('validate_predictions').getOrCreate();"
        f"rows=spark.sql('select count(*) as c from {args.table}').collect()[0]['c'];"
        "print(rows)"
    )

    cmd = [
        "docker",
        "exec",
        args.container,
        "python",
        "-c",
        python_snippet,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)

    row_count = int(result.stdout.strip().splitlines()[-1])
    print(f"prediction_rows={row_count}")
    if row_count < args.min_rows:
        raise SystemExit(
            f"Validation failed: expected >= {args.min_rows} rows in {args.table}, got {row_count}"
        )
    print("validation_status=passed")


if __name__ == "__main__":
    main()

