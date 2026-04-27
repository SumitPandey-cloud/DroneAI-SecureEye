# weapon_prepare.py
# Extracts roboflow zip, augments dataset, creates data.yaml for YOLOv8

import zipfile
import shutil
import yaml
import cv2
from pathlib import Path
from tkinter import Tk, filedialog, messagebox
from weapon_config import DATASET_DIR, BASE, CLASSES
from weapon_augment import run_all_weapon_augmentations, load_labels

AUG_DIR = DATASET_DIR / "augmented"

def extract_zip():
    root = Tk(); root.withdraw(); root.attributes("-topmost", True)
    messagebox.showinfo("Select ZIP",
        "Select the Roboflow dataset ZIP file you downloaded.")
    path = filedialog.askopenfilename(
        title="Select Roboflow ZIP",
        filetypes=[("ZIP files","*.zip")]
    )
    root.destroy()
    if not path:
        print("[ERROR] No ZIP selected."); return None

    extract_to = DATASET_DIR / "raw"
    if extract_to.exists():
        shutil.rmtree(str(extract_to))
    extract_to.mkdir(parents=True, exist_ok=True)

    print(f"[EXTRACT] Extracting {Path(path).name}...")
    with zipfile.ZipFile(path,'r') as z:
        z.extractall(str(extract_to))
    print(f"[EXTRACT] Done → {extract_to}")
    return extract_to

def find_split_dirs(raw_dir):
    splits = {}
    for split in ["train","valid","val","test"]:
        for candidate in raw_dir.rglob(split):
            if candidate.is_dir():
                img_dir = candidate / "images"
                lbl_dir = candidate / "labels"
                if img_dir.exists() and lbl_dir.exists():
                    key = "valid" if split in ["valid","val"] else split
                    splits[key] = (img_dir, lbl_dir)
                    break
    return splits

def augment_split(img_dir, lbl_dir, split_name):
    out_img = AUG_DIR / split_name / "images"
    out_lbl = AUG_DIR / split_name / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    images = list(img_dir.glob("*.jpg")) + \
             list(img_dir.glob("*.jpeg")) + \
             list(img_dir.glob("*.png"))

    # Copy originals first
    for img_path in images:
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        if not lbl_path.exists():
            continue
        shutil.copy(str(img_path), str(out_img/img_path.name))
        shutil.copy(str(lbl_path), str(out_lbl/lbl_path.name))

    if split_name != "train":
        print(f"[SKIP AUG] {split_name} — no augmentation on val/test")
        return

    # Collect all for mixing
    all_imgs  = [p for p in images
                 if (lbl_dir/(p.stem+".txt")).exists()]
    all_lines = [load_labels(lbl_dir/(p.stem+".txt")) for p in all_imgs]

    print(f"\n[AUG] Augmenting {len(all_imgs)} training images...")
    total = 0
    for i, img_path in enumerate(all_imgs):
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        print(f"[{i+1}/{len(all_imgs)}] {img_path.name}")
        total += run_all_weapon_augmentations(
            img_path, lbl_path, out_img, out_lbl, all_imgs, all_lines
        )
    print(f"\n[AUG] Total augmented images: {total}\n")

def create_yaml():
    data = {
        "path"  : str(AUG_DIR).replace("\\","/"),
        "train" : "train/images",
        "val"   : "valid/images",
        "test"  : "test/images",
        "nc"    : len(CLASSES),
        "names" : CLASSES
    }
    yaml_path = BASE / "weapon_data.yaml"
    with open(str(yaml_path),"w") as f:
        yaml.dump(data, f, default_flow_style=False)
    print(f"[YAML] Saved → {yaml_path}")
    return yaml_path

def run_prepare():
    print("\n[PREPARE] Starting dataset preparation...\n")
    raw_dir = extract_zip()
    if raw_dir is None: return

    splits = find_split_dirs(raw_dir)
    if not splits:
        print("[ERROR] Could not find train/valid/test folders in ZIP.")
        print("[INFO]  Expected structure: train/images, train/labels etc.")
        return

    print(f"[FOUND] Splits: {list(splits.keys())}\n")

    for split_name,(img_dir,lbl_dir) in splits.items():
        print(f"\n[SPLIT] Processing: {split_name}")
        augment_split(img_dir, lbl_dir, split_name)

    yaml_path = create_yaml()
    print(f"\n[DONE] Dataset ready.")
    print(f"[DONE] YAML → {yaml_path}\n")

if __name__ == "__main__":
    run_prepare()