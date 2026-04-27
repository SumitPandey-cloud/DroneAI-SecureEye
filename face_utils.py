import cv2
import numpy as np
from config import IMG_SIZE
from gpu_init import get_model

def detect_faces(img_bgr):
    return get_model().get(img_bgr)

def crop_face(img_bgr, face, pad=0.35):
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = face.bbox.astype(int)
    bw = x2 - x1
    bh = y2 - y1
    x1 = max(0, int(x1 - pad * bw))
    y1 = max(0, int(y1 - pad * bh))
    x2 = min(w, int(x2 + pad * bw))
    y2 = min(h, int(y2 + pad * bh))
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return cv2.resize(crop, IMG_SIZE)

def best_face(img_bgr):
    faces = detect_faces(img_bgr)
    if not faces:
        return None
    faces = sorted(faces,
                   key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),
                   reverse=True)
    return crop_face(img_bgr, faces[0])

def draw_faces(img_bgr):
    faces = detect_faces(img_bgr)
    out = img_bgr.copy()
    for f in faces:
        x1, y1, x2, y2 = f.bbox.astype(int)
        conf = round(float(f.det_score), 2)
        cv2.rectangle(out, (x1,y1), (x2,y2), (0,255,0), 2)
        cv2.putText(out, f"Face {conf}", (x1, y1-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    return out, len(faces)