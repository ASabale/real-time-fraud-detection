import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PIPELINES_DIR = ROOT / "pipelines"
if str(PIPELINES_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINES_DIR))

