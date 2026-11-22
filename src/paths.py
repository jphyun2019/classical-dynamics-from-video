"""Central place for project paths so every script agrees on where things live."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"              # downloaded archives + extracted contents (untrusted)
GENERATED = DATA / "generated"  # data we generate ourselves with the lab's make_data.py logic
PROCESSED = DATA / "processed"  # our preprocessed arrays (Phase 1+)
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"
LAB_REPO = ROOT / "external" / "lab_repo"

DATASETS = ("spring_mass", "single_pendulum", "double_pendulum")
