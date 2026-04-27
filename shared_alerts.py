# shared_alerts.py
# In-memory store for the latest alert
# alert_system.py writes here instantly when an alert fires
# api.py reads from here for /api/alerts/latest

import threading
import time

_lock        = threading.Lock()
_latest      = None   # dict with alert data
_last_read_ts = 0.0   # timestamp when last read by frontend

def push_alert(alert_type, person, weapon, confidence, lat, lon, snap_path=""):
    """Called by alert_system.py immediately when alert fires."""
    global _latest
    with _lock:
        _latest = {
            "alert_type"  : alert_type,
            "person"      : person,
            "weapon"      : weapon,
            "confidence"  : round(float(confidence), 3),
            "lat"         : lat,
            "lon"         : lon,
            "snap"        : str(snap_path),
            "timestamp"   : time.strftime("%Y-%m-%d %H:%M:%S"),
            "ts_epoch"    : time.time(),   # used to detect NEW alerts
        }

def get_latest(since_epoch=0.0):
    """Returns latest alert only if it's newer than since_epoch."""
    with _lock:
        if _latest and _latest["ts_epoch"] > since_epoch:
            return dict(_latest)
    return None

def clear():
    global _latest
    with _lock:
        _latest = None