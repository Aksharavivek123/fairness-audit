"""Platform-agnostic paths. Override with env vars DATA_ROOT / OUTPUT_ROOT / MODEL_ROOT.

Kaggle : DATA_ROOT=/kaggle/input/<dataset>  OUTPUT_ROOT=/kaggle/working
Colab  : Drive project folder
Local  : ./data and ./outputs
"""
import os
from pathlib import Path


def platform() -> str:
    if os.path.exists("/kaggle/working"):
        return "kaggle"
    if os.path.exists("/content") and os.path.exists("/content/drive"):
        return "colab"
    return "local"


def _default_roots():
    p = platform()
    if p == "kaggle":
        return Path("/kaggle/working/raw"), Path("/kaggle/working")
    if p == "colab":
        base = Path("/content/drive/MyDrive/Final_Project_Fairness_Auditing")
        return base / "data" / "raw", base
    return Path("data/raw"), Path("outputs")


_d, _o = _default_roots()
DATA_ROOT = Path(os.environ.get("DATA_ROOT", _d))
OUTPUT_ROOT = Path(os.environ.get("OUTPUT_ROOT", _o))
MODEL_ROOT = Path(os.environ.get("MODEL_ROOT", OUTPUT_ROOT / "models"))
V2_DIR = OUTPUT_ROOT / "data_v2"
RESULTS_DIR = OUTPUT_ROOT / "results"
FIGURES_DIR = OUTPUT_ROOT / "figures"


def ensure(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
