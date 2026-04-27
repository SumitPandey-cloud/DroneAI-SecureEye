from pathlib import Path

DESKTOP     = Path("C:/Users/rajku/Desktop/FaceSystem")
DATASET_DIR = DESKTOP / "dataset"
DATASET_DIR.mkdir(parents=True, exist_ok=True)

MIN_LOCAL_IMGS = 5
CAPTURE_COUNT  = 10
IMG_SIZE       = (224, 224)
DET_SIZE       = (640, 640)
DET_THRESH     = 0.30
JPEG_QUALITY   = 95
GPU_ID         = 0
MODEL_NAME     = "buffalo_l"

def get_person_dirs(name):
    raw = DATASET_DIR / name / "raw"
    aug = DATASET_DIR / name / "augmented"
    raw.mkdir(parents=True, exist_ok=True)
    aug.mkdir(parents=True, exist_ok=True)
    return raw, aug