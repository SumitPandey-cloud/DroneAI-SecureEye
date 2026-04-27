# weapon_config.py

from pathlib import Path
import torch

BASE        = Path("C:/Users/rajku/Desktop/FaceSystem")
WEAPON_DIR  = BASE / "weapon"
DATASET_DIR = WEAPON_DIR / "dataset"
RUNS_DIR    = WEAPON_DIR / "runs"
MODELS_DIR  = WEAPON_DIR / "models"

for d in [DATASET_DIR, RUNS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

MODEL_SIZE     = "yolov8m.pt"
EPOCHS         = 50
BATCH_SIZE     = 8
IMG_TRAIN_SIZE = 640
DEVICE         = 0 if torch.cuda.is_available() else "cpu"
WORKERS        = 2
LR0            = 0.01
LRF            = 0.01
MOMENTUM       = 0.937
WEIGHT_DECAY   = 0.0005
CONF_THRESH    = 0.25
IOU_THRESH     = 0.45
JPEG_QUALITY   = 95

# ── Detection thresholds ─────────────────────────────────
LIVE_CONF      = 0.50   # low — catch everything possible
CONFIRM_CONF   = 0.80  # high — only alert when very sure

# ── Tracking / confirmation settings ─────────────────────
TRACK_FRAMES_TO_CONFIRM = 3    # seen in 3 frames = confirmed
TRACK_FRAMES_TO_LOSE    = 10   # not seen in 10 frames = lost
IOU_TRACK_THRESH        = 0.30 # overlap needed to match same object

CLASSES = ["gun", "knife", "rifle"]

SAFE_KNIFE_CONTEXTS = [
    "coconut", "fruit", "shop", "market", "stall",
    "kitchen", "restaurant", "hotel", "food", "cutting board",
    "vegetable", "roadside", "vendor", "counter"
]