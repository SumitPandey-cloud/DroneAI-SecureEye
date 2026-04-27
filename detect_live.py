# detect_live.py
# Live face detection + recognition via webcam
# GPU accelerated | Drone optimized | 7m range

import cv2
import pickle
import numpy as np
from pathlib import Path
from gpu_init import get_model
import time

# ── Settings ────────────────────────────────────────────────
DB_PATH        = Path("C:/Users/rajku/Desktop/FaceSystem/face_db.pkl")
SIMILARITY_THR = 0.35    # lower = stricter match
UNKNOWN_LABEL  = "Unknown"
FRAME_SKIP     = 2        # detect every N frames for speed
BOX_COLOR_KNOWN   = (0, 255, 0)
BOX_COLOR_UNKNOWN = (0, 0, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# ── Load DB ──────────────────────────────────────────────────
def load_db():
    if not DB_PATH.exists():
        print("[ERROR] face_db.pkl not found. Run encode_faces.py first.")
        return None
    with open(str(DB_PATH), "rb") as f:
        db = pickle.load(f)
    print(f"[DB] Loaded {len(db)} person(s): {list(db.keys())}")
    return db

# ── Cosine similarity ─────────────────────────────────────────
def cosine_sim(a, b):
    a = a / (np.linalg.norm(a) + 1e-6)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-6)
    return np.dot(b, a)

# ── Match face against DB ─────────────────────────────────────
def match_face(embedding, db):
    best_name  = UNKNOWN_LABEL
    best_score = -1.0

    for name, embeddings in db.items():
        sims   = cosine_sim(embedding, embeddings)
        score  = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_name  = name

    if best_score < SIMILARITY_THR:
        return UNKNOWN_LABEL, best_score
    return best_name, best_score

# ── Draw box + label ──────────────────────────────────────────
def draw_result(frame, face, name, score):
    x1, y1, x2, y2 = face.bbox.astype(int)
    color = BOX_COLOR_KNOWN if name != UNKNOWN_LABEL else BOX_COLOR_UNKNOWN

    # Box
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)

    # Label background
    label = f"{name}  {score:.2f}"
    (tw, th), _ = cv2.getTextSize(label, FONT, 0.65, 2)
    cv2.rectangle(frame, (x1, y1-th-10), (x1+tw+6, y1), color, -1)
    cv2.putText(frame, label, (x1+3, y1-5), FONT, 0.65, (0,0,0), 2)

    # Landmarks (5 points)
    if face.kps is not None:
        for kp in face.kps.astype(int):
            cv2.circle(frame, tuple(kp), 2, (0,255,255), -1)

# ── Main live detection loop ──────────────────────────────────
def run_live():
    db = load_db()
    if db is None:
        return

    model = get_model()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,    1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # reduce lag

    if not cap.isOpened():
        print("[ERROR] Camera not found.")
        return

    print("\n[LIVE] Running — press ESC to quit\n")

    frame_count = 0
    last_results = []
    fps_time = time.time()
    fps = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame_count += 1

        # FPS counter
        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_time, 1e-6))
        fps_time = now

        # Only run detection every FRAME_SKIP frames
        if frame_count % FRAME_SKIP == 0:
            # Enhance for drone conditions
            enhanced = preprocess_drone(frame)
            faces    = model.get(enhanced)

            last_results = []
            for face in faces:
                name, score = match_face(face.normed_embedding, db)
                last_results.append((face, name, score))

        # Draw all results
        for face, name, score in last_results:
            draw_result(frame, face, name, score)

        # HUD
        h, w = frame.shape[:2]
        cv2.putText(frame, f"FPS: {fps:.1f}", (10,35), FONT, 1.0, (0,255,255), 2)
        cv2.putText(frame, f"Faces: {len(last_results)}", (10,75), FONT, 1.0, (0,200,255), 2)
        cv2.putText(frame, f"DB: {len(db)} person(s)", (10,115), FONT, 0.7, (200,200,200), 2)
        cv2.putText(frame, "RTX 3050 GPU | Buffalo_L", (10, h-15), FONT, 0.6, (100,255,100), 2)
        cv2.putText(frame, "ESC = Quit", (w-150, 35), FONT, 0.7, (200,200,200), 2)

        cv2.imshow("FaceSystem — Live Detection [RTX 3050]", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[DONE] Live detection stopped.")

# ── Drone preprocessing ───────────────────────────────────────
def preprocess_drone(frame):
    # Denoise for drone vibration blur
    denoised = cv2.fastNlMeansDenoisingColored(frame, None, 6, 6, 7, 21)

    # CLAHE for contrast in outdoor/variable lighting
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge([l,a,b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Sharpen to recover drone blur
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)

    return sharpened

if __name__ == "__main__":
    run_live()