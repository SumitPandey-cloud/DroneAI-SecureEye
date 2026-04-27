# encode_faces.py
# Scans dataset/raw folders, extracts 512-d embeddings, saves face_db.pkl

import cv2
import pickle
import numpy as np
from pathlib import Path
from config import DATASET_DIR
from gpu_init import get_model

def build_face_database():
    model = get_model()
    db = {}

    persons = [p for p in DATASET_DIR.iterdir() if p.is_dir()]
    if not persons:
        print("[ERROR] No persons found in dataset. Run collector first.")
        return

    print(f"\n[ENCODE] Found {len(persons)} person(s) in dataset.\n")

    for person_dir in persons:
        name = person_dir.name
        raw_dir = person_dir / "raw"

        if not raw_dir.exists():
            print(f"[SKIP] No raw folder for {name}")
            continue

        images = list(raw_dir.glob("*.jpg")) + list(raw_dir.glob("*.png"))
        if not images:
            print(f"[SKIP] No images for {name}")
            continue

        embeddings = []
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Resize for model input
            img_resized = cv2.resize(img, (640, 640))
            faces = model.get(img_resized)

            if not faces:
                # Try original size
                faces = model.get(img)

            if faces:
                # Take highest confidence face
                face = sorted(faces, key=lambda f: f.det_score, reverse=True)[0]
                emb = face.normed_embedding
                embeddings.append(emb)

        if embeddings:
            db[name] = np.array(embeddings)
            print(f"[ENCODED] {name} → {len(embeddings)} embeddings")
        else:
            print(f"[WARN] No embeddings extracted for {name}")

    db_path = Path("C:/Users/rajku/Desktop/FaceSystem") / "face_db.pkl"
    with open(str(db_path), "wb") as f:
        pickle.dump(db, f)

    print(f"\n[DONE] Database saved → face_db.pkl")
    print(f"[DONE] Total persons : {len(db)}")
    print(f"[DONE] Path          : {db_path}\n")

if __name__ == "__main__":
    build_face_database()