"""Where heavy artefacts live. Override with the RA_DATA environment variable."""

import os
from pathlib import Path

DATA = Path(os.environ.get("RA_DATA", Path.home() / "ra_data"))
WEIGHTS = DATA / "weights"
ORACLE = DATA / "oracle"
DATASETS = DATA / "datasets"
RUNS = DATA / "runs"
