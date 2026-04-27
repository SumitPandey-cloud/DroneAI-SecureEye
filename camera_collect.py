import cv2
import numpy as np
from config import CAPTURE_COUNT, get_person_dirs
from face_utils import draw_faces, best_face

def run_camera(name):
    raw_dir, _ = get_person_dirs(name)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)

    if not cap.isOpened():
        print("[ERROR] Camera not found.")
        return []

    captured = []
    count = 0
    print(f"\n[CAMERA] SPACE = capture | ESC = quit | Need {CAPTURE_COUNT} images\n")

    while count < CAPTURE_COUNT:
        ret, frame = cap.read()
        if not ret:
            continue

        display, num_faces = draw_faces(frame)
        h = display.shape[0]

        cv2.putText(display, f"Captured: {count}/{CAPTURE_COUNT}",
                    (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
        cv2.putText(display, f"Faces detected: {num_faces}",
                    (10,80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,200,255), 2)
        cv2.putText(display, "SPACE = Capture   ESC = Quit",
                    (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200,200,200), 2)
        cv2.putText(display, f"Person: {name}",
                    (10, h-15), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100,255,100), 2)

        cv2.imshow("FaceSystem Camera [RTX 3050]", display)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            print("[QUIT] Exited early.")
            break

        if key == 32:
            if num_faces == 0:
                print("[SKIP] No face detected.")
                continue
            face = best_face(frame)
            if face is not None:
                out = raw_dir / f"cam_{count:04d}.jpg"
                cv2.imwrite(str(out), face, [cv2.IMWRITE_JPEG_QUALITY, 95])
                captured.append(str(out))
                count += 1
                print(f"[CAPTURED] {count}/{CAPTURE_COUNT} — {out.name}")
                flash = np.ones_like(frame) * 255
                cv2.imshow("FaceSystem Camera [RTX 3050]", flash)
                cv2.waitKey(80)

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[CAMERA] {len(captured)} images saved.")
    return captured