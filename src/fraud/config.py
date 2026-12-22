"""Path defaults that work both locally and on Kaggle Notebooks."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KAGGLE_WORKING = Path("/kaggle/working")


def _find_kaggle_input():
    """Kaggle mounts inputs at different depths depending on the UI version
    (/kaggle/input/<name>/ or /kaggle/input/competitions/<name>/ ...): search for the CSV."""
    root = Path("/kaggle/input")
    if not root.exists():
        return None
    hits = sorted(root.rglob("train_transaction.csv"))
    return hits[0].parent if hits else None


KAGGLE_INPUT = _find_kaggle_input()
ON_KAGGLE = KAGGLE_INPUT is not None

# Raw Kaggle CSVs
RAW_DIR = KAGGLE_INPUT if ON_KAGGLE else PROJECT_ROOT
# Where everything we produce goes
WORK_DIR = KAGGLE_WORKING if ON_KAGGLE else PROJECT_ROOT
PROCESSED_DIR = WORK_DIR / "data" / "processed"
RUNS_DIR = WORK_DIR / "outputs" / "runs"

SEED = 42
