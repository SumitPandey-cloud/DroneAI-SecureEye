import cv2
import json
import time
from config import get_person_dirs
from augmentation import run_all_augmentations

def build_dataset(name, raw_image_paths):
    raw_dir, aug_dir = get_person_dirs(name)

    print(f"\n[BUILD] Starting for '{name}' — {len(raw_image_paths)} raw images\n")

    manifest = {
        "person": name,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "raw_count": len(raw_image_paths),
        "augmented_count": 0,
        "files": []
    }

    total_aug = 0

    for i, path in enumerate(raw_image_paths):
        img = cv2.imread(path)
        if img is None:
            print(f"[SKIP] Cannot read: {path}")
            continue
        base_name = f"{name}_{i:04d}"
        print(f"[{i+1}/{len(raw_image_paths)}] Processing {base_name}...")
        count = run_all_augmentations(img, aug_dir, base_name)
        total_aug += count
        manifest["files"].append({
            "raw": path,
            "base": base_name,
            "augmented": count
        })

    manifest["augmented_count"] = total_aug
    manifest_path = raw_dir.parent / "manifest.json"
    with open(str(manifest_path), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n{'='*50}")
    print(f"  Person     : {name}")
    print(f"  Raw Images : {len(raw_image_paths)}")
    print(f"  Augmented  : {total_aug} images")
    print(f"  Saved to   : {aug_dir}")
    print(f"  Manifest   : {manifest_path}")
    print(f"{'='*50}\n")