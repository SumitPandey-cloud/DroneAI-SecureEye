import cv2
from tkinter import Tk, filedialog, messagebox
from pathlib import Path
from config import MIN_LOCAL_IMGS, get_person_dirs
from face_utils import best_face

def run_local(name):
    raw_dir, _ = get_person_dirs(name)

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    messagebox.showinfo(
        "Local Upload",
        f"Select MINIMUM {MIN_LOCAL_IMGS} images of '{name}'.\nOnly clear face photos."
    )

    files = filedialog.askopenfilenames(
        title=f"Select minimum {MIN_LOCAL_IMGS} images",
        filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")]
    )
    root.destroy()

    if len(files) < MIN_LOCAL_IMGS:
        print(f"[ERROR] Selected {len(files)}. Need minimum {MIN_LOCAL_IMGS}.")
        return []

    saved = []
    for i, fp in enumerate(files):
        img = cv2.imread(fp)
        if img is None:
            print(f"[SKIP] Unreadable: {fp}")
            continue
        face = best_face(img)
        if face is None:
            print(f"[SKIP] No face found: {Path(fp).name}")
            continue
        out = raw_dir / f"local_{i:04d}.jpg"
        cv2.imwrite(str(out), face, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved.append(str(out))
        print(f"[SAVED] {out.name}")

    print(f"\n[LOCAL] {len(saved)} images saved.")
    return saved