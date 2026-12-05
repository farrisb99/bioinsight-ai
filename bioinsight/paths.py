"""Shared runtime data location, separate from source files in tests and deployments."""
import os
from pathlib import Path


def data_root():
    configured = os.environ.get("BIOINSIGHT_DATA_DIR")
    return Path(configured).expanduser().resolve() if configured else Path(__file__).resolve().parents[1] / "data"
