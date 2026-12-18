from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
UNKNOWN_DIR = ROOT / "unknown_faces"

EMB_FILE = DATA_DIR / "embeddings.pkl"
MODEL_FILE = MODEL_DIR / "ensemble.pkl"
DB_FILE = DATA_DIR / "attendance.db"

for _d in (DATASET_DIR, DATA_DIR, MODEL_DIR, REPORT_DIR, UNKNOWN_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_THRESHOLD = 0.60   # used only if open-set calibration is skipped
