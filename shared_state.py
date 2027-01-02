# shared_state.py — always latest frame only

import threading
import time

_lock          = threading.Lock()
_latest_frame  = None
_frame_time    = 0.0
_latest_detections = {
    "faces"   : [],
    "weapons" : [],
    "threats" : 0,
    "unknowns": 0
}

def set_frame(frame):
    global _latest_frame, _frame_time
    with _lock:
        _latest_frame = frame
        _frame_time   = time.time()

def get_frame():
    with _lock:
        if _latest_frame is None:
            return None
        return _latest_frame.copy()

def get_frame_age():
    with _lock:
        return time.time() - _frame_time

def set_detections(faces, weapons, threats, unknowns):
    global _latest_detections
    with _lock:
        _latest_detections = {
            "faces"   : faces,
            "weapons" : weapons,
            "threats" : threats,
            "unknowns": unknowns
        }

def get_detections():
    with _lock:
        return dict(_latest_detections)