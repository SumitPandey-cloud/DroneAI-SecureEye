# weapon_detect.py
# Backend zoom + parallel analysis + clean feed output

import cv2
import numpy as np
import time
import threading
import queue
from pathlib import Path
from tkinter import Tk, filedialog
from weapon_confirm import confirm_detection
from weapon_config import (CLASSES, LIVE_CONF,
                           TRACK_FRAMES_TO_CONFIRM,
                           TRACK_FRAMES_TO_LOSE,
                           IOU_TRACK_THRESH)

FONT       = cv2.FONT_HERSHEY_SIMPLEX
MODEL_PATH = Path("C:/Users/rajku/Desktop/FaceSystem/weapon/models/weapon_best.pt")
_clahe     = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))

# ════════════════════════════════════════════════════════════
#  PREPROCESS
# ════════════════════════════════════════════════════════════
def preprocess(frame):
    lab   = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l     = _clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

# ════════════════════════════════════════════════════════════
#  BACKEND ZOOM + DEEP ANALYSIS
# ════════════════════════════════════════════════════════════
def backend_zoom_analyse(frame, bbox, cls, conf, result_dict, tid):
    h, w     = frame.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in bbox]
    bw,bh    = x2-x1, y2-y1

    # Multiple zoom levels — all on backend
    zooms = {}

    # Zoom 1 — tight crop
    pad = 0.1
    zx1 = max(0, int(x1-pad*bw)); zy1 = max(0, int(y1-pad*bh))
    zx2 = min(w, int(x2+pad*bw)); zy2 = min(h, int(y2+pad*bh))
    crop1 = frame[zy1:zy2, zx1:zx2]
    if crop1.size > 0:
        zooms["tight"] = cv2.resize(crop1, (320,320))

    # Zoom 2 — medium crop
    pad = 0.3
    zx1 = max(0, int(x1-pad*bw)); zy1 = max(0, int(y1-pad*bh))
    zx2 = min(w, int(x2+pad*bw)); zy2 = min(h, int(y2+pad*bh))
    crop2 = frame[zy1:zy2, zx1:zx2]
    if crop2.size > 0:
        zooms["medium"] = cv2.resize(crop2, (320,320))

    # Zoom 3 — wide crop with context
    pad = 0.6
    zx1 = max(0, int(x1-pad*bw)); zy1 = max(0, int(y1-pad*bh))
    zx2 = min(w, int(x2+pad*bw)); zy2 = min(h, int(y2+pad*bh))
    crop3 = frame[zy1:zy2, zx1:zx2]
    if crop3.size > 0:
        zooms["wide"] = cv2.resize(crop3, (320,320))

    # Run confirmation on each zoom level
    results_per_zoom = {}
    for zoom_name, zoom_img in zooms.items():
        confirmed, fconf, flags = confirm_detection(
            zoom_img,
            np.array([0, 0, zoom_img.shape[1], zoom_img.shape[0]]),
            cls, conf
        )
        results_per_zoom[zoom_name] = {
            "confirmed" : confirmed,
            "fconf"     : fconf,
            "flags"     : flags
        }

    # Also run on full frame context
    full_confirmed, full_fconf, full_flags = confirm_detection(
        frame, bbox, cls, conf
    )
    results_per_zoom["full"] = {
        "confirmed" : full_confirmed,
        "fconf"     : full_fconf,
        "flags"     : full_flags
    }

    # Final decision — majority vote across zoom levels
    confirmed_votes = sum(
        1 for r in results_per_zoom.values() if r["confirmed"]
    )
    total_votes     = len(results_per_zoom)
    final_confirmed = confirmed_votes >= (total_votes // 2 + 1)

    # Best confidence score across all zooms
    best_conf = max(r["fconf"] for r in results_per_zoom.values())

    # Combine all flags
    all_flags = []
    for r in results_per_zoom.values():
        all_flags.extend(r["flags"])
    all_flags = list(set(all_flags))

    result_dict[tid] = {
        "confirmed"  : final_confirmed,
        "final_conf" : best_conf,
        "flags"      : all_flags,
        "votes"      : f"{confirmed_votes}/{total_votes}",
        "zooms"      : list(zooms.keys())
    }

# ════════════════════════════════════════════════════════════
#  IOU
# ════════════════════════════════════════════════════════════
def calc_iou(b1, b2):
    x1 = max(b1[0],b2[0]); y1 = max(b1[1],b2[1])
    x2 = min(b1[2],b2[2]); y2 = min(b1[3],b2[3])
    inter = max(0,x2-x1)*max(0,y2-y1)
    if inter == 0: return 0.0
    a1 = (b1[2]-b1[0])*(b1[3]-b1[1])
    a2 = (b2[2]-b2[0])*(b2[3]-b2[1])
    return inter/(a1+a2-inter+1e-6)

# ════════════════════════════════════════════════════════════
#  TRACKER
# ════════════════════════════════════════════════════════════
class WeaponTracker:
    def __init__(self):
        self.tracks      = {}
        self.next_id     = 0
        self.ana_threads = {}
        self.ana_results = {}
        self._lock       = threading.Lock()

    def update(self, detections, frame):
        updated = set()

        for bbox,cls,conf in detections:
            best_iou = IOU_TRACK_THRESH
            match_id = None
            for tid,t in self.tracks.items():
                iou = calc_iou(bbox, t["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    match_id = tid

            if match_id is not None:
                self.tracks[match_id]["bbox"]  = bbox
                self.tracks[match_id]["conf"]  = conf
                self.tracks[match_id]["cls"]   = cls
                self.tracks[match_id]["seen"] += 1
                self.tracks[match_id]["lost"]  = 0
                updated.add(match_id)
            else:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {
                    "bbox"      : bbox,
                    "cls"       : cls,
                    "conf"      : conf,
                    "seen"      : 1,
                    "lost"      : 0,
                    "confirmed" : False,
                    "final_conf": 0.0,
                    "flags"     : [],
                    "votes"     : "0/0",
                    "status"    : "TRACKING"
                }
                updated.add(tid)

        # lost tracks
        dead = []
        for tid in self.tracks:
            if tid not in updated:
                self.tracks[tid]["lost"] += 1
                if self.tracks[tid]["lost"] > TRACK_FRAMES_TO_LOSE:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]
            with self._lock:
                self.ana_results.pop(tid, None)

        # collect any finished analysis results
        with self._lock:
            for tid, res in list(self.ana_results.items()):
                if tid in self.tracks:
                    self.tracks[tid]["confirmed"]  = res["confirmed"]
                    self.tracks[tid]["final_conf"] = res["final_conf"]
                    self.tracks[tid]["flags"]      = res["flags"]
                    self.tracks[tid]["votes"]      = res["votes"]
            self.ana_results.clear()

        # launch parallel backend zoom+analyse for each track
        for tid, t in self.tracks.items():
            if t["seen"] >= TRACK_FRAMES_TO_CONFIRM:
                # only launch if no thread running for this tid
                existing = self.ana_threads.get(tid)
                if existing is None or not existing.is_alive():
                    frame_copy = frame.copy()
                    thread = threading.Thread(
                        target=backend_zoom_analyse,
                        args=(frame_copy, t["bbox"], t["cls"],
                              t["conf"], self.ana_results, tid),
                        daemon=True
                    )
                    self.ana_threads[tid] = thread
                    thread.start()
                self.tracks[tid]["status"] = \
                    "CONFIRMED THREAT" if t["confirmed"] \
                    else f"ANALYSING [{t['votes']}]"
            else:
                self.tracks[tid]["status"] = \
                    f"TRACKING [{t['seen']}/{TRACK_FRAMES_TO_CONFIRM}]"

        return self.tracks

# ════════════════════════════════════════════════════════════
#  DRAW ON FEED — clean, no zoom shown
# ════════════════════════════════════════════════════════════
def draw_track(frame, track):
    x1,y1,x2,y2 = [int(v) for v in track["bbox"]]
    status       = track["status"]
    cls          = track["cls"]
    conf         = track["conf"]
    confirmed    = track["confirmed"]
    final_conf   = track["final_conf"]
    flags        = track["flags"]

    if confirmed:
        color = (0,0,255)
        label = f"THREAT:{cls.upper()} {final_conf:.2f}"
    elif "ANALYSING" in status:
        color = (0,165,255)
        label = f"ANALYSING:{cls} {conf:.2f} {status.split('[')[1] if '[' in status else ''}"
    else:
        color = (0,255,255)
        label = f"{status} {cls} {conf:.2f}"

    cv2.rectangle(frame,(x1,y1),(x2,y2),color,3)
    (tw,th),_ = cv2.getTextSize(label,FONT,0.65,2)
    cv2.rectangle(frame,(x1,y1-th-12),(x1+tw+6,y1),color,-1)
    cv2.putText(frame,label,(x1+3,y1-5),FONT,0.65,(255,255,255),2)

    if confirmed:
        for i,flag in enumerate(flags[:2]):
            cv2.putText(frame,f"  {flag}",
                       (x1,y2+20+i*20),FONT,0.45,color,1)

def load_model():
    from ultralytics import YOLO
    if not MODEL_PATH.exists():
        print(f"[ERROR] Model not found: {MODEL_PATH}")
        return None
    print(f"[MODEL] Loading {MODEL_PATH.name}...")
    model = YOLO(str(MODEL_PATH))
    print("[MODEL] Ready.")
    return model

# ════════════════════════════════════════════════════════════
#  LIVE DETECTION
# ════════════════════════════════════════════════════════════
def live_weapon_detect():
    model   = load_model()
    if model is None: return
    tracker = WeaponTracker()

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,          60)
    cap.set(cv2.CAP_PROP_AUTOFOCUS,    1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    if not cap.isOpened():
        print("[ERROR] Camera not found."); return

    print("\n[LIVE] Running — ESC to quit")
    print("[INFO] Yellow=tracking | Orange=analysing | Red=confirmed\n")

    raw_q    = queue.Queue(maxsize=1)
    result_q = queue.Queue(maxsize=1)
    stop_evt = threading.Event()

    def camera_reader():
        while not stop_evt.is_set():
            ret,frame = cap.read()
            if not ret: continue
            if raw_q.full():
                try: raw_q.get_nowait()
                except: pass
            raw_q.put(frame)

    def inference_worker():
        while not stop_evt.is_set():
            try:
                frame = raw_q.get(timeout=0.1)
            except:
                continue
            enhanced   = preprocess(frame)
            results    = model(enhanced, conf=LIVE_CONF,
                               device=0, verbose=False,
                               iou=0.3,
                               agnostic_nms=True,
                               max_det=10)[0]
            detections = []
            for box in results.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                bbox   = box.xyxy[0].cpu().numpy()
                cls    = CLASSES[cls_id] if cls_id < len(CLASSES) \
                         else "unknown"
                detections.append((bbox, cls, conf))

            # update tracker — launches parallel zoom threads
            tracks = tracker.update(detections, frame)

            if result_q.full():
                try: result_q.get_nowait()
                except: pass
            result_q.put((frame.copy(), dict(tracks)))

    t1 = threading.Thread(target=camera_reader,    daemon=True)
    t2 = threading.Thread(target=inference_worker, daemon=True)
    t1.start(); t2.start()

    last_frame  = None
    last_tracks = {}
    fps         = 0.0
    fps_time    = time.time()
    alert_time  = 0

    while True:
        try:
            last_frame, last_tracks = result_q.get_nowait()
        except:
            pass

        if last_frame is None:
            if cv2.waitKey(1)&0xFF==27: break
            continue

        display  = last_frame.copy()
        threats  = 0
        tracking = 0
        analysing= 0

        for tid,track in last_tracks.items():
            draw_track(display, track)
            if track["confirmed"]:
                threats += 1
            elif "ANALYSING" in track["status"]:
                analysing += 1
            else:
                tracking += 1

        if threats > 0:
            alert_time = time.time()

        if time.time()-alert_time < 3.0:
            overlay = display.copy()
            cv2.rectangle(overlay,(0,0),
                         (display.shape[1],65),(0,0,180),-1)
            cv2.addWeighted(overlay,0.6,display,0.4,0,display)
            cv2.putText(display,
                       f"WEAPON CONFIRMED — {threats} THREAT(S)",
                       (10,45),FONT,1.3,(255,255,255),3)

        now      = time.time()
        fps      = 0.85*fps+0.15*(1.0/max(now-fps_time,1e-6))
        fps_time = now
        h2,w2    = display.shape[:2]

        cv2.putText(display,f"FPS:{fps:.1f}",
                    (10,35),FONT,1.0,(0,255,255),2)
        cv2.putText(display,
                    f"Threats:{threats} Analysing:{analysing} Tracking:{tracking}",
                    (10,75),FONT,0.75,(0,200,255),2)
        cv2.putText(display,"RTX 3050 | YOLOv8 | Multi-Zoom Backend",
                    (10,h2-15),FONT,0.6,(100,255,100),2)
        cv2.putText(display,"ESC=Quit",
                    (w2-130,35),FONT,0.7,(200,200,200),2)

        cv2.imshow("WeaponSystem — Live [RTX 3050]",display)
        if cv2.waitKey(1)&0xFF==27: break

    stop_evt.set()
    cap.release()
    cv2.destroyAllWindows()

# ════════════════════════════════════════════════════════════
#  IMAGE DETECTION
# ════════════════════════════════════════════════════════════
def image_weapon_detect():
    model = load_model()
    if model is None: return

    root = Tk(); root.withdraw(); root.attributes("-topmost",True)
    path = filedialog.askopenfilename(
        title="Select Image",
        filetypes=[("Images","*.jpg *.jpeg *.png *.bmp")]
    )
    root.destroy()
    if not path: return

    img = cv2.imread(path)
    if img is None: return

    print(f"\n[IMAGE] {Path(path).name}")
    start    = time.time()
    enhanced = preprocess(img)
    results  = model(enhanced, conf=LIVE_CONF,
                    device=0, verbose=False)[0]
    out      = img.copy()

    if not results.boxes:
        print("[RESULT] No weapons detected.")
    else:
        ana_results = {}
        threads     = []

        # Launch parallel zoom+analyse for each detection
        for i,box in enumerate(results.boxes):
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            bbox   = box.xyxy[0].cpu().numpy()
            cls    = CLASSES[cls_id] if cls_id < len(CLASSES) \
                     else "unknown"
            t = threading.Thread(
                target=backend_zoom_analyse,
                args=(img.copy(), bbox, cls, conf, ana_results, i),
                daemon=True
            )
            threads.append((i, bbox, cls, conf, t))
            t.start()

        # Wait for all analysis threads
        for i,bbox,cls,conf,t in threads:
            t.join(timeout=3.0)

        # Draw results
        for i,bbox,cls,conf,_ in threads:
            res = ana_results.get(i, {})
            confirmed  = res.get("confirmed",  False)
            final_conf = res.get("final_conf", conf)
            flags      = res.get("flags",      [])
            votes      = res.get("votes",      "?")

            x1,y1,x2,y2 = [int(v) for v in bbox]
            color = (0,0,255) if confirmed else (0,165,255)
            label = f"{'THREAT' if confirmed else 'POSSIBLE'}:{cls} {final_conf:.2f} [{votes}]"

            cv2.rectangle(out,(x1,y1),(x2,y2),color,3)
            (tw,th),_ = cv2.getTextSize(label,FONT,0.7,2)
            cv2.rectangle(out,(x1,y1-th-12),(x1+tw+6,y1),color,-1)
            cv2.putText(out,label,(x1+3,y1-5),FONT,0.7,(255,255,255),2)
            for j,flag in enumerate(flags[:2]):
                cv2.putText(out,f"  {flag}",
                           (x1,y2+20+j*20),FONT,0.45,color,1)

            print(f"  [{i}] {cls} conf:{conf:.3f} "
                  f"confirmed:{confirmed} "
                  f"final:{final_conf:.3f} votes:{votes}")
            print(f"       flags:{flags}")

    elapsed = time.time()-start
    print(f"[TIME] {elapsed:.3f}s")
    h2 = out.shape[0]
    cv2.putText(out,f"RTX 3050 | YOLOv8 | {elapsed:.2f}s",
                (10,h2-15),FONT,0.6,(100,255,100),2)

    save_path = Path(path).parent / \
                f"weapon_result_{Path(path).stem}.jpg"
    cv2.imwrite(str(save_path),out,[cv2.IMWRITE_JPEG_QUALITY,95])
    print(f"[SAVED] {save_path}")
    cv2.imshow("WeaponSystem — Image Detection",out)
    cv2.waitKey(0)
    cv2.destroyAllWindows()