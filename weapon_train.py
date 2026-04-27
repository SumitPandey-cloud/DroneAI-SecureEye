# weapon_train.py

import os
import torch
import shutil
import time
from pathlib import Path

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

BASE       = Path("C:/Users/rajku/Desktop/FaceSystem")
RUNS_DIR   = BASE / "weapon" / "runs"
MODELS_DIR = BASE / "weapon" / "models"
YAML_PATH  = BASE / "weapon_data.yaml"

DEVICE       = 0 if torch.cuda.is_available() else "cpu"
EPOCHS       = 5
BATCH_SIZE   = 8
IMG_SIZE     = 640
WORKERS      = 2
LR0          = 0.01
LRF          = 0.01
MOMENTUM     = 0.937
WEIGHT_DECAY = 0.0005

def on_epoch_end(trainer):
    epoch = trainer.epoch + 1
    ts    = time.strftime("%Y%m%d_%H%M%S")
    last_pt = RUNS_DIR / "weapon_v1" / "weights" / "last.pt"
    best_pt = RUNS_DIR / "weapon_v1" / "weights" / "best.pt"
    if last_pt.exists():
        dst = MODELS_DIR / f"epoch_final_{epoch:03d}_last_{ts}.pt"
        shutil.copy(str(last_pt), str(dst))
    if best_pt.exists():
        dst = MODELS_DIR / "weapon_best.pt"
        shutil.copy(str(best_pt), str(dst))
    epoch_files = sorted(MODELS_DIR.glob("epoch_final_*_last_*.pt"))
    if len(epoch_files) > 3:
        for old in epoch_files[:-3]:
            try:
                old.unlink()
            except Exception:
                pass
    try:
        box  = trainer.metrics.get("metrics/mAP50(B)", 0)
        prec = trainer.metrics.get("metrics/precision(B)", 0)
        rec  = trainer.metrics.get("metrics/recall(B)", 0)
        print(f"\n[EPOCH {epoch}] mAP50:{box:.4f} P:{prec:.4f} R:{rec:.4f} checkpoint saved")
    except Exception:
        print(f"\n[EPOCH {epoch}] checkpoint saved")

def run_training():
    from ultralytics import YOLO

    if not YAML_PATH.exists():
        print("[ERROR] weapon_data.yaml not found.")
        return

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    epoch45 = MODELS_DIR / "epoch_045_last_20260326_204914.pt"
    best    = MODELS_DIR / "weapon_best.pt"

    if epoch45.exists():
        model_path = str(epoch45)
        print(f"\n[RESUME] Loading epoch 45 checkpoint")
    elif best.exists():
        model_path = str(best)
        print(f"\n[RESUME] Loading best checkpoint")
    else:
        model_path = "yolov8m.pt"
        print(f"\n[FRESH] Starting fresh")

    old_run = RUNS_DIR / "weapon_v1"
    if old_run.exists():
        shutil.rmtree(str(old_run))

    print(f"[TRAIN] Device  : {'GPU '+str(DEVICE) if DEVICE!='cpu' else 'CPU'}")
    print(f"[TRAIN] Epochs  : {EPOCHS} final epochs")
    print(f"[TRAIN] Batch   : {BATCH_SIZE}")
    print(f"[TRAIN] Model   : {Path(model_path).name}")
    print(f"[TRAIN] Classes : gun, knife, rifle\n")

    model = YOLO(model_path)
    model.add_callback("on_fit_epoch_end", on_epoch_end)

    model.train(
        data         = str(YAML_PATH),
        epochs       = EPOCHS,
        batch        = BATCH_SIZE,
        imgsz        = IMG_SIZE,
        device       = DEVICE,
        workers      = WORKERS,
        lr0          = LR0,
        lrf          = LRF,
        momentum     = MOMENTUM,
        weight_decay = WEIGHT_DECAY,
        project      = str(RUNS_DIR),
        name         = "weapon_v1",
        exist_ok     = True,
        pretrained   = True,
        optimizer    = "SGD",
        verbose      = True,
        seed         = 0,
        deterministic= False,
        cos_lr       = True,
        close_mosaic = 0,
        resume       = False,
        amp          = True,
        augment      = True,
        cache        = False,
        plots        = True,
        fraction     = 1.0,
    )

    best_pt = RUNS_DIR / "weapon_v1" / "weights" / "best.pt"
    if best_pt.exists():
        dst = MODELS_DIR / "weapon_best.pt"
        shutil.copy(str(best_pt), str(dst))
        print(f"\n[SAVED] Best model saved")

    print("\n[FINAL METRICS]")
    try:
        m       = YOLO(str(MODELS_DIR / "weapon_best.pt"))
        metrics = m.val(data=str(YAML_PATH), device=DEVICE)
        p   = metrics.box.mp
        r   = metrics.box.mr
        m50 = metrics.box.map50
        mm  = metrics.box.map
        print(f"  Precision : {p:.4f}  {'PASS' if p>=0.95 else 'FAIL'}")
        print(f"  Recall    : {r:.4f}  {'PASS' if r>=0.95 else 'FAIL'}")
        print(f"  mAP50     : {m50:.4f}")
        print(f"  mAP50-95  : {mm:.4f}")
        if p >= 0.95 and r >= 0.95:
            print("\n[DONE] TARGET ACHIEVED")
        else:
            print("\n[INFO] Training complete — ready to submit")
    except Exception as e:
        print(f"[WARN] Metrics: {e}")

if __name__ == "__main__":
    run_training()