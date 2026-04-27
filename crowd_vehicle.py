# crowd_vehicle.py
# Crowd + Vehicle + Number Plate detection
# Uses pretrained YOLOv8n + EasyOCR — no custom training

import cv2
import numpy as np
import threading
import time
import easyocr
from ultralytics import YOLO
from pathlib import Path

BASE = Path("C:/Users/rajku/Desktop/FaceSystem")

CROWD_THRESHOLD = 8

# COCO classes we care about
PERSON_CLASS   = 0
VEHICLE_CLASSES = {
    2 : "car",
    3 : "motorcycle",
    5 : "bus",
    7 : "truck",
    1 : "bicycle"
}

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Colors
COLOR_PERSON  = (40, 200, 80)    # green
COLOR_VEHICLE = (200, 120, 40)   # blue
COLOR_PLATE   = (40, 160, 255)   # orange

# Global OCR reader — load once
_ocr_reader  = None
_ocr_lock    = threading.Lock()
_ocr_loading = False

def get_ocr():
    global _ocr_reader, _ocr_loading
    with _ocr_lock:
        if _ocr_reader is None and not _ocr_loading:
            _ocr_loading = True
            def _load():
                global _ocr_reader
                print("[OCR] Loading EasyOCR...")
                _ocr_reader = easyocr.Reader(
                    ['en'],
                    gpu=True,
                    verbose=False
                )
                print("[OCR] EasyOCR ready.")
            t = threading.Thread(target=_load, daemon=True)
            t.start()
    return _ocr_reader

def load_coco_model():
    print("[YOLO] Loading YOLOv8n pretrained...")
    model = YOLO("yolov8n.pt")
    print("[YOLO] YOLOv8n ready.")
    return model

def read_plate(crop, ocr):
    """Read number plate text from cropped image"""
    if crop is None or crop.size == 0 or ocr is None:
        return None
    try:
        # Preprocess for better OCR
        gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, None, fx=2, fy=2,
                            interpolation=cv2.INTER_CUBIC)
        blur    = cv2.GaussianBlur(resized, (3,3), 0)
        _, thresh = cv2.threshold(blur, 0, 255,
                                  cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        results = ocr.readtext(thresh, allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789')
        if not results:
            return None
        # Get highest confidence result
        best = max(results, key=lambda x: x[2])
        text = best[1].strip().upper().replace(" ", "")
        conf = best[2]
        if conf > 0.3 and len(text) >= 4:
            return text
    except:
        pass
    return None

def detect_plate_in_vehicle(frame, vehicle_bbox, ocr):
    """Find and read number plate within vehicle region"""
    fh, fw = frame.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in vehicle_bbox]
    x1=max(0,x1); y1=max(0,y1)
    x2=min(fw,x2); y2=min(fh,y2)

    vehicle_crop = frame[y1:y2, x1:x2]
    if vehicle_crop.size == 0:
        return None, None

    vh, vw = vehicle_crop.shape[:2]

    # Number plate is usually in bottom 40% of vehicle
    plate_region = vehicle_crop[int(vh*0.55):vh, :]

    # Try to find plate by edge detection
    gray    = cv2.cvtColor(plate_region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    edges   = cv2.Canny(blurred, 30, 150)
    contours,_ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    plate_bbox  = None
    plate_text  = None
    best_area   = 0

    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        area     = w * h
        ar       = w / max(h, 1)

        # Plate aspect ratio roughly 2:1 to 5:1
        if 1.5 < ar < 6.0 and area > 500:
            if area > best_area:
                best_area = area
                # Absolute coords in frame
                abs_x1 = x1 + x
                abs_y1 = y1 + int(vh*0.55) + y
                abs_x2 = abs_x1 + w
                abs_y2 = abs_y1 + h
                plate_crop = frame[abs_y1:abs_y2, abs_x1:abs_x2]
                text = read_plate(plate_crop, ocr)
                if text:
                    plate_text = text
                    plate_bbox = (abs_x1, abs_y1, abs_x2, abs_y2)

    # If no plate found by contour, try reading whole bottom region
    if plate_text is None:
        abs_y_start = y1 + int(vh*0.55)
        full_bottom = frame[abs_y_start:y2, x1:x2]
        text = read_plate(full_bottom, ocr)
        if text:
            plate_text = text
            plate_bbox = (x1, abs_y_start, x2, y2)

    return plate_text, plate_bbox

def draw_person(frame, bbox, idx):
    fh,fw = frame.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in bbox]
    x1=max(0,x1); y1=max(0,y1); x2=min(fw,x2); y2=min(fh,y2)
    color = COLOR_PERSON

    # Soft fill
    overlay = frame.copy()
    cv2.rectangle(overlay,(x1,y1),(x2,y2),color,-1)
    cv2.addWeighted(overlay,0.04,frame,0.96,0,frame)

    # Border
    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)

    # Corner accents
    L=14; T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)

    # Label
    label = f"Person {idx+1}"
    (tw,th),_ = cv2.getTextSize(label,FONT,0.45,1)
    ty = max(y1-6,th+6)
    cv2.rectangle(frame,(x1,ty-th-6),(x1+tw+8,ty+2),color,-1)
    cv2.putText(frame,label,(x1+4,ty),FONT,0.45,(0,0,0),1)

def draw_vehicle(frame, bbox, cls_name, plate_text=None, plate_bbox=None):
    fh,fw = frame.shape[:2]
    x1,y1,x2,y2 = [int(v) for v in bbox]
    x1=max(0,x1); y1=max(0,y1); x2=min(fw,x2); y2=min(fh,y2)
    color = COLOR_VEHICLE

    cv2.rectangle(frame,(x1,y1),(x2,y2),color,1)

    L=14; T=2
    for px,py,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
        cv2.line(frame,(px,py),(px+dx*L,py),color,T)
        cv2.line(frame,(px,py),(px,py+dy*L),color,T)

    label = f"{cls_name.upper()}"
    if plate_text:
        label += f"  {plate_text}"
    (tw,th),_ = cv2.getTextSize(label,FONT,0.48,1)
    ty = max(y1-6,th+6)
    cv2.rectangle(frame,(x1,ty-th-6),(x1+tw+8,ty+2),color,-1)
    cv2.putText(frame,label,(x1+4,ty),FONT,0.48,(255,255,255),1)

    # Draw plate box
    if plate_bbox:
        px1,py1,px2,py2 = plate_bbox
        cv2.rectangle(frame,(px1,py1),(px2,py2),COLOR_PLATE,2)
        if plate_text:
            (ptw,pth),_ = cv2.getTextSize(plate_text,FONT,0.5,1)
            cv2.rectangle(frame,(px1,py2),(px1+ptw+8,py2+pth+8),COLOR_PLATE,-1)
            cv2.putText(frame,plate_text,(px1+4,py2+pth+4),FONT,0.5,(0,0,0),1)

def draw_crowd_count(frame, count, threshold):
    """Draw crowd count overlay on frame"""
    fh,fw = frame.shape[:2]
    if count >= threshold:
        color = (50,50,220)
        overlay = frame.copy()
        cv2.rectangle(overlay,(0,fh-50),(fw,fh),color,-1)
        cv2.addWeighted(overlay,0.5,frame,0.5,0,frame)
        label = f"CROWD ALERT  {count} PEOPLE DETECTED"
    else:
        color = COLOR_PERSON
        label = f"People: {count}"

    (tw,th),_ = cv2.getTextSize(label,FONT,0.6,2)
    cv2.putText(frame,label,(10,fh-16),FONT,0.6,(255,255,255),2)

class CrowdVehicleDetector:
    def __init__(self):
        self.model       = load_coco_model()
        self.ocr         = None
        self._ocr_thread = None
        self._load_ocr()

        # Alert state
        self._last_crowd_alert   = 0
        self._last_plate_alerts  = {}
        self._last_noplate_alerts = {}
        self.COOLDOWN = 15

        # Async plate reading
        self._plate_results  = {}
        self._plate_threads  = {}
        self._plate_lock     = threading.Lock()

    def _load_ocr(self):
        def _load():
            print("[OCR] Loading EasyOCR...")
            self.ocr = easyocr.Reader(['en'], gpu=True, verbose=False)
            print("[OCR] EasyOCR ready.")
        self._ocr_thread = threading.Thread(target=_load, daemon=True)
        self._ocr_thread.start()

    def _async_plate_read(self, frame, vehicle_bbox, vid):
        text, bbox = detect_plate_in_vehicle(frame, vehicle_bbox, self.ocr)
        with self._plate_lock:
            self._plate_results[vid] = {
                "text": text,
                "bbox": bbox,
                "t"   : time.time()
            }

    def process(self, frame):
        """
        Process frame — returns annotated frame + alert info
        """
        results = self.model(
            frame,
            conf    = 0.4,
            device  = 0,
            verbose = False,
            classes = list(VEHICLE_CLASSES.keys()) + [PERSON_CLASS]
        )[0]

        persons  = []
        vehicles = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            bbox   = box.xyxy[0].cpu().numpy()

            if cls_id == PERSON_CLASS:
                persons.append(bbox)
            elif cls_id in VEHICLE_CLASSES:
                vehicles.append((bbox, VEHICLE_CLASSES[cls_id], conf))

        # Draw persons
        for i, bbox in enumerate(persons):
            draw_person(frame, bbox, i)

        # Draw vehicles + plates
        alerts = []
        for vid, (vbbox, vcls, vconf) in enumerate(vehicles):
            # Check plate cache
            with self._plate_lock:
                cached = self._plate_results.get(vid)

            plate_text = None
            plate_bbox = None

            if cached and time.time()-cached["t"] < 3.0:
                plate_text = cached["text"]
                plate_bbox = cached["bbox"]
            else:
                # Start async plate reading
                existing = self._plate_threads.get(vid)
                if existing is None or not existing.is_alive():
                    t = threading.Thread(
                        target=self._async_plate_read,
                        args=(frame.copy(), vbbox, vid),
                        daemon=True
                    )
                    self._plate_threads[vid] = t
                    t.start()

            draw_vehicle(frame, vbbox, vcls, plate_text, plate_bbox)

            # Generate alerts
            now = time.time()
            if plate_text:
                last = self._last_plate_alerts.get(plate_text, 0)
                if now - last > self.COOLDOWN:
                    self._last_plate_alerts[plate_text] = now
                    alerts.append({
                        "type"  : "PLATE_DETECTED",
                        "plate" : plate_text,
                        "vehicle": vcls,
                        "bbox"  : vbbox
                    })
            else:
                last = self._last_noplate_alerts.get(vid, 0)
                if now - last > self.COOLDOWN:
                    self._last_noplate_alerts[vid] = now
                    alerts.append({
                        "type"   : "NO_PLATE",
                        "vehicle": vcls,
                        "bbox"   : vbbox
                    })

        # Crowd count
        crowd_count = len(persons)
        draw_crowd_count(frame, crowd_count, CROWD_THRESHOLD)

        # Crowd alert
        crowd_alert = None
        now = time.time()
        if crowd_count >= CROWD_THRESHOLD:
            if now - self._last_crowd_alert > self.COOLDOWN:
                self._last_crowd_alert = now
                crowd_alert = {
                    "type" : "CROWD",
                    "count": crowd_count
                }

        return frame, crowd_count, vehicles, alerts, crowd_alert