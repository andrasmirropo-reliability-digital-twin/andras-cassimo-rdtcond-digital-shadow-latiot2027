"""Paths shared by the review-analysis scripts. Override with RDT_ROOT / RDT_RAW / RDT_OUT."""
import os
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RDT_ROOT", HERE.parent))
RAW = Path(os.environ.get("RDT_RAW", ROOT / "data/experimental/raw_pi"))     # the seven E10 daily CSV (Zenodo)
OUT = Path(os.environ.get("RDT_OUT", HERE / "out")); OUT.mkdir(parents=True, exist_ok=True)
GRID_OLD = ROOT / "data/simulated/processed/legacy/E08_estimator_grid_L47uH_stale.npz"
OUT_ = str(OUT) + os.sep; RAW_ = str(RAW) + os.sep
