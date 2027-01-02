import sys, os, cv2, pickle, csv, base64, time, threading
import numpy as np
from pathlib import Path
from flask import Blueprint, jsonify, request, session, Response
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from paths import BASE
DATASET_DIR = BASE / "dataset"
DB_PATH     = BASE / "face_db.pkl"
LOG_FILE    = BASE / "logs" / "detection_log.csv"
SNAP_DIR    = BASE / "snapshots"

api_bp = Blueprint("api", __name__)

def auth_required(f):
    from functools import wraps
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

def valid_name(name):
    """A person's name is also a folder name, so it must not lead to another folder."""
    return bool(name) and not name.startswith(".") and not name.endswith(".") \
        and not any(c in '<>:"/\\|?*' or ord(c) < 32 for c in name)

def load_db():
    if DB_PATH.exists():
        with open(str(DB_PATH), "rb") as f: return pickle.load(f)
    return {}

def save_db(db):
    with open(str(DB_PATH), "wb") as f: pickle.dump(db, f)

_face_model = None
_face_lock  = threading.Lock()

def get_face_model():
    global _face_model
    with _face_lock:
        if _face_model is None:
            from insightface.app import FaceAnalysis
            _face_model = FaceAnalysis(name="buffalo_l",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
            _face_model.prepare(ctx_id=0, det_size=(640, 640), det_thresh=0.25)
    return _face_model


# ═══════════════════════════════════════════════════════════════
# SHARPENING PIPELINE
# Built once at startup — reused every frame, zero allocation cost
# ═══════════════════════════════════════════════════════════════

# Unsharp mask kernel — amplifies edges without blowing highlights
_SHARP_KERNEL = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]], dtype=np.float32)

# CLAHE — stronger for raw feed, milder for detection-overlay feed
_clahe_raw = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))

# Cache for the latest processed frame
_frame_cache = {
    "jpeg": None,   # base64 string ready to send
    "t":    0.0,
}
_cache_lock = threading.Lock()


def _sharpen(frame: np.ndarray) -> np.ndarray:
    """
    Full GPU/CPU sharpening pipeline — runs every frame when detection is idle.

    Steps:
    1. CLAHE on LAB L-channel  → boosts local contrast + recovers shadow detail
    2. Unsharp mask             → sharpens edges without haloing
    3. filter2D kernel          → second-pass edge crispness
    """
    # ── Step 1: CLAHE on luminance only (doesn't affect hue/saturation) ──
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = _clahe_raw.apply(l)
    frame = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # ── Step 2: Unsharp mask ──
    # Subtract a blurred copy → mathematically amplifies high-frequency edges
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=1.2, sigmaY=1.2)
    frame = cv2.addWeighted(frame, 1.65, blurred, -0.65, 0)

    # ── Step 3: Sharpen kernel (second pass for fine detail) ──
    frame = cv2.filter2D(frame, -1, _SHARP_KERNEL)

    return frame


def _encode(frame: np.ndarray, quality: int) -> str:
    """Encode frame to base64 JPEG string."""
    _, buf = cv2.imencode(".jpg", frame, [
        cv2.IMWRITE_JPEG_QUALITY,     quality,
        cv2.IMWRITE_JPEG_OPTIMIZE,    1,
        cv2.IMWRITE_JPEG_PROGRESSIVE, 0,   # baseline = faster browser decode
    ])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("utf-8")


# ─────────────────────────────────────────────────────────────
# Background sharpen-and-cache thread
# Continuously grabs the latest frame from shared_state,
# sharpens it, and caches the encoded result.
# video_feed() just returns the cache — zero processing per request.
# ─────────────────────────────────────────────────────────────
def _sharpen_worker():
    while True:
        try:
            import shared_state as _ss

            frame = _ss.get_frame()

            if frame is None:
                # No detection running — drop the last frame of the previous run
                with _cache_lock:
                    _frame_cache["jpeg"] = None
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]

            # ── Determine if detection overlays are present ──
            # combined_run writes annotated frames; those already have
            # CLAHE applied so we skip the sharpening pipeline.
            # We only sharpen raw frames (detection idle).
            # Since combined_run ALWAYS writes annotated frames when running,
            # we apply a lighter pass here (unsharp only, no CLAHE).

            # Light unsharp mask on detection frame — sharpens bbox labels
            # without interfering with the colour-coded overlays
            if w > 0 and h > 0:
                blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=0.8, sigmaY=0.8)
                frame   = cv2.addWeighted(frame, 1.5, blurred, -0.5, 0)

            # Scale to 960px wide if larger (keeps bounding boxes legible)
            if w > 960:
                frame = cv2.resize(frame,
                                   (960, int(h * 960 / w)),
                                   interpolation=cv2.INTER_LANCZOS4)
            elif w < 640:
                # Upscale tiny frames (detection ran at 360p)
                frame = cv2.resize(frame,
                                   (640, int(h * 640 / w)),
                                   interpolation=cv2.INTER_CUBIC)

            b64 = _encode(frame, quality=88)

            with _cache_lock:
                _frame_cache["jpeg"] = b64
                _frame_cache["t"]    = time.time()

        except Exception as e:
            print(f"[SHARP] {e}")
            time.sleep(0.05)


_sharp_thread = threading.Thread(target=_sharpen_worker, daemon=True)
_sharp_thread.start()


# ═══════════════════════════════════════════════════════════════
# VIDEO FEED ENDPOINT
# Zero processing — just returns the pre-sharpened cached frame.
# Total server time per request: ~1-2ms (just dict lookup + jsonify).
# ═══════════════════════════════════════════════════════════════
@api_bp.route("/video_feed")
@auth_required
def video_feed():
    with _cache_lock:
        cached = _frame_cache.get("jpeg")

    if cached:
        return jsonify({"frame": cached})

    # Fallback: no cached frame yet — try shared_state directly
    import shared_state
    frame = shared_state.get_frame()
    if frame is None:
        return jsonify({"frame": None})

    h, w = frame.shape[:2]
    if w > 960:
        frame = cv2.resize(frame, (960, int(h * 960 / w)),
                           interpolation=cv2.INTER_LANCZOS4)
    return jsonify({"frame": _encode(frame, quality=88)})


# ── SYSTEM ────────────────────────────────────────────
@api_bp.route("/system/status")
@auth_required
def system_status():
    from app import system_state
    return jsonify({"running": system_state["running"]})

@api_bp.route("/system/start", methods=["POST"])
@auth_required
def system_start():
    from app import system_state, run_detection

    if system_state["running"]:
        return jsonify({"status": "already_running"})

    stop = threading.Event()
    t = threading.Thread(target=run_detection, args=(stop, system_state["thread"]), daemon=True)
    system_state.update(running=True, thread=t, stop=stop)
    t.start()
    return jsonify({"status": "started"})

@api_bp.route("/system/stop", methods=["POST"])
@auth_required
def system_stop():
    from app import system_state
    if system_state["stop"]:
        system_state["stop"].set()
    system_state["running"] = False
    return jsonify({"status": "stopped"})


# ── DETECTIONS ────────────────────────────────────────
@api_bp.route("/detections")
@auth_required
def get_detections():
    import shared_state
    return jsonify(shared_state.get_detections())


# ── STATS ─────────────────────────────────────────────
@api_bp.route("/stats")
@auth_required
def stats():
    db        = load_db()
    persons   = len(db)
    total_emb = sum(len(v) for v in db.values())
    alerts = 0; threats = 0
    if LOG_FILE.exists():
        with open(str(LOG_FILE), "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows   = list(reader)
            alerts = len(rows)
            threats = sum(1 for r in rows if "WEAPON" in r.get("alert_type", ""))
    snaps = len(list(SNAP_DIR.glob("*.jpg"))) if SNAP_DIR.exists() else 0
    return jsonify({"persons": persons, "embeddings": total_emb,
                    "alerts": alerts, "threats": threats, "snapshots": snaps})


# ── ALERTS ────────────────────────────────────────────
@api_bp.route("/alerts")
@auth_required
def get_alerts():
    if not LOG_FILE.exists(): return jsonify([])
    with open(str(LOG_FILE), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.reverse()
    return jsonify(rows[:100])

@api_bp.route("/alerts/clear", methods=["POST"])
@auth_required
def clear_alerts():
    if LOG_FILE.exists(): LOG_FILE.unlink()
    return jsonify({"status": "cleared"})

@api_bp.route("/alerts/latest")
@auth_required
def get_latest_alert():
    try:
        import shared_alerts
        since = float(request.args.get("since", 0))
        alert = shared_alerts.get_latest(since_epoch=since)
        if alert:
            return jsonify({"alert": alert, "has_alert": True})
        return jsonify({"has_alert": False})
    except Exception as e:
        return jsonify({"has_alert": False, "error": str(e)})


# ── PERSONS ───────────────────────────────────────────
@api_bp.route("/persons")
@auth_required
def get_persons():
    db = load_db(); persons = []
    if not DATASET_DIR.exists(): return jsonify([])
    for name in DATASET_DIR.iterdir():
        if not name.is_dir(): continue
        raw_count = len(list((name / "raw").glob("*.jpg"))) if (name / "raw").exists() else 0
        aug_count = len(list((name / "augmented").glob("*.jpg"))) if (name / "augmented").exists() else 0
        enc_count = len(db.get(name.name, [])) if name.name in db else 0
        img_b64 = None
        raw_dir = name / "raw"
        if raw_dir.exists():
            imgs = list(raw_dir.glob("*.jpg"))
            if imgs:
                with open(str(imgs[-1]), "rb") as f:
                    img_b64 = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()
        persons.append({"name": name.name, "raw": raw_count,
                        "augmented": aug_count, "embeddings": enc_count,
                        "image": img_b64})
    return jsonify(persons)

@api_bp.route("/persons/<name>/delete", methods=["POST"])
@auth_required
def delete_person(name):
    import shutil
    if not valid_name(name): return jsonify({"error": "Invalid name"}), 400
    person_dir = DATASET_DIR / name
    if person_dir.exists(): shutil.rmtree(str(person_dir))
    db = load_db()
    if name in db: del db[name]; save_db(db)
    return jsonify({"status": "deleted", "name": name})

@api_bp.route("/persons/<name>/add_images", methods=["POST"])
@auth_required
def add_images(name):
    if not valid_name(name): return jsonify({"error": "Invalid name"}), 400
    files = request.files.getlist("images")
    if not files: return jsonify({"error": "No images"}), 400
    raw_dir = DATASET_DIR / name / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    model = get_face_model(); db = load_db()
    existing = len(list(raw_dir.glob("*.jpg")))
    saved = 0; new_embs = []
    for i, file in enumerate(files):
        img_array = np.frombuffer(file.read(), np.uint8)
        img       = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None: continue
        faces = model.get(img)
        if not faces: continue
        face = sorted(faces,
                      key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]),
                      reverse=True)[0]
        h, w = img.shape[:2]
        x1, y1, x2, y2 = face.bbox.astype(int)
        pad = 0.35; bw, bh = x2-x1, y2-y1
        x1 = max(0, int(x1-pad*bw)); y1 = max(0, int(y1-pad*bh))
        x2 = min(w, int(x2+pad*bw)); y2 = min(h, int(y2+pad*bh))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0: continue
        out = raw_dir / f"web_{existing+saved:04d}.jpg"
        cv2.imwrite(str(out), cv2.resize(crop, (224, 224)),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        new_embs.append(face.normed_embedding)
        saved += 1
    if new_embs:
        existing_embs = db.get(name, np.array([]))
        db[name] = (np.vstack([existing_embs, np.array(new_embs)])
                    if len(existing_embs) > 0 else np.array(new_embs))
        save_db(db)
    return jsonify({"status": "success", "saved": saved,
                    "embeddings": len(db.get(name, []))})

@api_bp.route("/persons/create", methods=["POST"])
@auth_required
def create_person():
    name = request.form.get("name", "").strip().replace(" ", "_")
    if not name: return jsonify({"error": "Name required"}), 400
    if not valid_name(name):
        return jsonify({"error": 'A name cannot start or end with a dot or contain < > : " / \\ | ? *'}), 400
    (DATASET_DIR / name / "raw").mkdir(parents=True, exist_ok=True)
    return jsonify({"status": "created", "name": name})


# ── STATISTICS ────────────────────────────────────────
@api_bp.route("/statistics")
@auth_required
def get_statistics():
    if not LOG_FILE.exists():
        return jsonify({"by_type": {}, "by_hour": {}, "by_person": {}, "total": 0})
    with open(str(LOG_FILE), "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_type = {}; by_hour = {}; by_person = {}
    for r in rows:
        t = r.get("alert_type", "UNKNOWN"); by_type[t] = by_type.get(t, 0) + 1
        ts = r.get("timestamp", "")
        if ts:
            try:
                hour = ts.split(" ")[1].split(":")[0]
                by_hour[hour] = by_hour.get(hour, 0) + 1
            except: pass
        p = r.get("person", "Unknown"); by_person[p] = by_person.get(p, 0) + 1
    return jsonify({"by_type": by_type, "by_hour": by_hour,
                    "by_person": by_person, "total": len(rows)})