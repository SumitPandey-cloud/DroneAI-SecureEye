# weapon_merge.py

import zipfile
import shutil
import yaml
from pathlib import Path

BASE        = Path("C:/Users/rajku/Desktop/FaceSystem")
NEW_ZIPS    = BASE / "weapon" / "new_dataset"
EXTRACT_DIR = NEW_ZIPS / "extracted"
MERGED_DIR  = BASE / "weapon" / "dataset" / "augmented"

TRAIN_IMG = MERGED_DIR / "train" / "images"
TRAIN_LBL = MERGED_DIR / "train" / "labels"
VAL_IMG   = MERGED_DIR / "valid" / "images"
VAL_LBL   = MERGED_DIR / "valid" / "labels"
TEST_IMG  = MERGED_DIR / "test"  / "images"
TEST_LBL  = MERGED_DIR / "test"  / "labels"

for d in [TRAIN_IMG, TRAIN_LBL, VAL_IMG, VAL_LBL,
          TEST_IMG, TEST_LBL, EXTRACT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

UNIFIED_CLASSES = ["gun", "knife", "rifle"]

CLASS_MAP = {
    "knife"         : "knife",
    "knives"        : "knife",
    "blade"         : "knife",
    "sharp"         : "knife",
    "rifle"         : "rifle",
    "riffle"        : "rifle",
    "long_gun"      : "rifle",
    "shotgun"       : "rifle",
    "sniper"        : "rifle",
    "assault_rifle" : "rifle",
    "ak47"          : "rifle",
    "m16"           : "rifle",
    "gun"           : "gun",
    "pistol"        : "gun",
    "handgun"       : "gun",
    "revolver"      : "gun",
    "firearm"       : "gun",
    "weapon"        : "gun",
    "police_pistol" : "gun",
    "police"        : "gun",
    "0"             : "gun",
    "1"             : "rifle",
}

# ════════════════════════════════════════════════════════════
#  EXTRACT ZIPS
# ════════════════════════════════════════════════════════════
def extract_all_zips():
    zips = list(NEW_ZIPS.glob("*.zip"))
    print(f"\n[EXTRACT] Found {len(zips)} ZIP files\n")
    for i, zip_path in enumerate(zips):
        out_dir = EXTRACT_DIR / zip_path.stem
        if out_dir.exists():
            print(f"[SKIP] Already extracted: {zip_path.name}")
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[{i+1}/{len(zips)}] Extracting {zip_path.name}...")
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            z.extractall(str(out_dir))
        print(f"  Done → {out_dir.name}")

# ════════════════════════════════════════════════════════════
#  READ CLASSES FROM YAML
# ════════════════════════════════════════════════════════════
def read_classes(dataset_dir):
    for yf in list(dataset_dir.rglob("data.yaml")) + \
              list(dataset_dir.rglob("*.yaml")):
        try:
            with open(str(yf)) as f:
                data = yaml.safe_load(f)
            if "names" in data:
                names = data["names"]
                if isinstance(names, dict):
                    return list(names.values())
                return names
        except Exception:
            continue
    return []

# ════════════════════════════════════════════════════════════
#  REMAP LABEL
# ════════════════════════════════════════════════════════════
def remap_label(lbl_path, src_classes, dst_path):
    lines = []
    try:
        with open(str(lbl_path)) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                if cls_id >= len(src_classes):
                    continue
                src_name = str(src_classes[cls_id]).lower()

                unified = "gun"
                for key, val in CLASS_MAP.items():
                    if key in src_name:
                        unified = val
                        break

                uid = UNIFIED_CLASSES.index(unified)
                lines.append(f"{uid} {' '.join(parts[1:])}")

        if lines:
            with open(str(dst_path), "w") as f:
                f.write("\n".join(lines))
            return True
    except Exception as e:
        print(f"[WARN] {lbl_path.name}: {e}")
    return False

# ════════════════════════════════════════════════════════════
#  MERGE ALL DATASETS
# ════════════════════════════════════════════════════════════
def merge_all():
    total_train = 0
    total_val   = 0
    total_test  = 0

    for dataset_dir in EXTRACT_DIR.iterdir():
        if not dataset_dir.is_dir():
            continue

        print(f"\n[MERGE] {dataset_dir.name}")
        src_classes = read_classes(dataset_dir)
        if not src_classes:
            print(f"  [WARN] No classes — skipping")
            continue
        print(f"  Classes: {src_classes}")

        for split in ["train", "valid", "val", "test"]:
            split_dir = None
            for candidate in dataset_dir.rglob(split):
                if candidate.is_dir():
                    split_dir = candidate
                    break
            if not split_dir:
                continue

            img_dir = split_dir / "images"
            lbl_dir = split_dir / "labels"
            if not img_dir.exists() or not lbl_dir.exists():
                continue

            if split == "train":
                out_img = TRAIN_IMG
                out_lbl = TRAIN_LBL
            elif split in ["valid", "val"]:
                out_img = VAL_IMG
                out_lbl = VAL_LBL
            else:
                out_img = TEST_IMG
                out_lbl = TEST_LBL

            images = list(img_dir.glob("*.jpg")) + \
                     list(img_dir.glob("*.jpeg")) + \
                     list(img_dir.glob("*.png"))

            copied = 0
            for img_path in images:
                lbl_path = lbl_dir / (img_path.stem + ".txt")
                if not lbl_path.exists():
                    continue

                unique   = f"{dataset_dir.name}_{img_path.name}"
                dst_img  = out_img / unique
                dst_lbl  = out_lbl / (Path(unique).stem + ".txt")

                shutil.copy(str(img_path), str(dst_img))
                remap_label(lbl_path, src_classes, dst_lbl)
                copied += 1

            if split == "train":
                total_train += copied
            elif split in ["valid", "val"]:
                total_val += copied
            else:
                total_test += copied

            print(f"  [{split}] {copied} images")

    print(f"\n[MERGE] Train : {total_train}")
    print(f"[MERGE] Val   : {total_val}")
    print(f"[MERGE] Test  : {total_test}")
    return total_train, total_val

# ════════════════════════════════════════════════════════════
#  UPDATE YAML
# ════════════════════════════════════════════════════════════
def update_yaml():
    data = {
        "path"  : str(MERGED_DIR).replace("\\", "/"),
        "train" : "train/images",
        "val"   : "valid/images",
        "test"  : "test/images",
        "nc"    : len(UNIFIED_CLASSES),
        "names" : UNIFIED_CLASSES
    }
    yaml_path = BASE / "weapon_data.yaml"
    with open(str(yaml_path), "w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"\n[YAML] Saved → {yaml_path}")
    print(f"[YAML] Classes: {UNIFIED_CLASSES}")

# ════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════
def run_merge():
    print("\n" + "="*50)
    print("  WEAPON DATASET MERGE")
    print("="*50)

    print("\n[STEP 1] Extracting ZIPs...")
    extract_all_zips()

    print("\n[STEP 2] Merging all datasets...")
    merge_all()

    print("\n[STEP 3] Updating YAML...")
    update_yaml()

    final_train = len(list(TRAIN_IMG.glob("*.jpg")))
    final_val   = len(list(VAL_IMG.glob("*.jpg")))

    print(f"\n{'='*50}")
    print(f"  MERGE COMPLETE")
    print(f"{'='*50}")
    print(f"  Train : {final_train:,} images")
    print(f"  Val   : {final_val:,} images")
    print(f"  Classes: {UNIFIED_CLASSES}")
    print(f"  Ready to train!")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    run_merge()