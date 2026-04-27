# recognize_image.py
# Detect and recognize faces in a single image file
# Drone optimized preprocessing

import cv2
import pickle
import numpy as np
from pathlib import Path
from tkinter import Tk, filedialog
from gpu_init import get_model
import time

DB_PATH        = Path("C:/Users/rajku/Desktop/FaceSystem/face_db.pkl")
SIMILARITY_THR = 0.35
UNKNOWN_LABEL  = "Unknown"
FONT           = cv2.FONT_HERSHEY_SIMPLEX

def load_db():
    if not DB_PATH.exists():
        print("[ERROR] face_db.pkl not found. Run encode_faces.py first.")
        return None
    with open(str(DB_PATH), "rb") as f:
        return pickle.load(f)

def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-6)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
    return np.dot(b, a)

def match_face(embedding, db):
    best_name  = UNKNOWN_LABEL
    best_score = -1.0
    for name, embeddings in db.items():
        sims  = cosine_sim(embedding, embeddings)
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_name  = name
    if best_score < SIMILARITY_THR:
        return UNKNOWN_LABEL, best_score
    return best_name, best_score

def preprocess_drone(frame):
    denoised = cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 21)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    return cv2.filter2D(enhanced, -1, kernel)

def run_image():
    db = load_db()
    if db is None:
        return

    model = get_model()

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()

    if not path:
        print("[ERROR] No image selected.")
        return

    img = cv2.imread(path)
    if img is None:
        print(f"[ERROR] Cannot read image: {path}")
        return

    print(f"\n[IMAGE] Processing: {Path(path).name}")

    start  = time.time()
    enhanced = preprocess_drone(img)
    faces  = model.get(enhanced)

    if not faces:
        print("[RESULT] No faces detected.")
        cv2.imshow("Result", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    result = img.copy()
    print(f"[RESULT] {len(faces)} face(s) found\n")

    for i, face in enumerate(faces):
        name, score = match_face(face.normed_embedding, db)
        x1,y1,x2,y2 = face.bbox.astype(int)
        color = (0,255,0) if name != UNKNOWN_LABEL else (0,0,255)

        cv2.rectangle(result, (x1,y1), (x2,y2), color, 2)
        label = f"{name}  {score:.2f}"
        (tw,th),_ = cv2.getTextSize(label, FONT, 0.7, 2)
        cv2.rectangle(result, (x1,y1-th-12),(x1+tw+6,y1), color, -1)
        cv2.putText(result, label, (x1+3,y1-5), FONT, 0.7, (0,0,0), 2)

        if face.kps is not None:
            for kp in face.kps.astype(int):
                cv2.circle(result, tuple(kp), 3, (0,255,255), -1)

        print(f"  Face {i+1}: {name}  (score: {score:.4f})")

    elapsed = time.time() - start
    print(f"\n[TIME] {elapsed:.3f}s")

    h, w = result.shape[:2]
    cv2.putText(result, f"RTX 3050 | Buffalo_L | {elapsed:.2f}s",
                (10, h-15), FONT, 0.6, (100,255,100), 2)

    out_path = Path("C:/Users/rajku/Desktop/FaceSystem") / f"result_{Path(path).stem}.jpg"
    cv2.imwrite(str(out_path), result, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"[SAVED] Result → {out_path}")

    cv2.imshow("FaceSystem — Image Recognition [RTX 3050]", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_image()