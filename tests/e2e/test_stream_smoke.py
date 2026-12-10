import os
import subprocess

import pytest


@pytest.mark.e2e
def test_stream_smoke():
    if os.getenv("RUN_E2E") != "1":
        pytest.skip("Set RUN_E2E=1 to execute end-to-end smoke test.")

    cmd = [
        "python",
        "loadtest/validate_predictions.py",
        "--container",
        os.getenv("SPARK_CONTAINER", "spark-iceberg"),
        "--table",
        os.getenv("PREDICTIONS_TABLE", "db.fraud_predictions"),
        "--min-rows",
        "1",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr

