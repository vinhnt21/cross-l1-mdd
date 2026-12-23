"""Locations used by every script. Override the last three with environment variables."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "records"
ORIGINAL, LOCAL, TRAIN_IDS = RECORDS / "original", RECORDS / "local", RECORDS / "train-ids"
RESULTS = Path(os.environ.get("MDD_RESULTS", ROOT / "results"))
DATA = Path(os.environ.get("MDD_DATA", ROOT / "data"))  # holds l2arctic/ and speechocean/
WORK = Path(os.environ.get("MDD_WORK", ROOT / "workdir"))  # caches, checkpoints, newly scored records
BASE_MODEL = os.environ.get("MDD_BASE_MODEL", "facebook/wav2vec2-xlsr-53-espeak-cv-ft")
RESULTS.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))  # makes apa_tier1 importable


def device():
    import torch

    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
