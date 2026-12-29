# alert_system.py
import os
import requests
import cv2
import time
import csv
import threading
from pathlib import Path
from datetime import datetime

BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHAT_ID   = os.environ.get("TELEGRAM_CHAT_ID", "")

BASE     = Path("C:/Users/rajku/Desktop/FaceSystem")
SNAP_DIR = BASE / "snapshots"
LOG_FILE = BASE / "logs" / "detection_log.csv"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

_last_alert = {}
COOLDOWN    = 10

# ════════════════════════════════════════════════════════════
#  SHARED ALERTS — instant UI push
# ════════════════════════════════════════════════════════════
try:
    import shared_alerts as _sa
    _HAS_SA = True
except ImportError:
    _HAS_SA = False

def _push_ui(alert_type, person, weapon, conf, lat, lon, snap=""):
    if _HAS_SA:
        try:
            _sa.push_alert(alert_type, person, weapon,
                           conf, lat, lon, snap)
        except Exception as e:
            print(f"[SHARED_ALERT] {e}")

# ════════════════════════════════════════════════════════════
#  TELEGRAM — runs in background thread so it never blocks
# ════════════════════════════════════════════════════════════
def _telegram_worker(fn, *args, **kwargs):
    t = threading.Thread(target=fn, args=args,
                         kwargs=kwargs, daemon=True)
    t.start()

def _send_message(text):
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
        data = {"chat_id":CHAT_ID,"text":text,"parse_mode":"HTML"}
        r = requests.post(url, data=data, timeout=10)
        if r.status_code == 200:
            print("[TELEGRAM] Message sent")
    except Exception as e:
        print(f"[TELEGRAM] Message error: {e}")

def _send_photo(img_path, caption=""):
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
        data = {"chat_id":CHAT_ID,"caption":caption,
                "parse_mode":"HTML"}
        with open(str(img_path),"rb") as p:
            r = requests.post(url, data=data,
                            files={"photo":p}, timeout=15)
        if r.status_code == 200:
            print("[TELEGRAM] Photo sent")
    except Exception as e:
        print(f"[TELEGRAM] Photo error: {e}")

def _send_location(lat, lon):
    try:
        url  = f"https://api.telegram.org/bot{BOT_TOKEN}/sendLocation"
        data = {"chat_id":CHAT_ID,
                "latitude":lat,"longitude":lon}
        requests.post(url, data=data, timeout=10)
        print(f"[TELEGRAM] Location sent: {lat},{lon}")
    except Exception as e:
        print(f"[TELEGRAM] Location error: {e}")

def _send_all(snap, msg, lat, lon):
    if not BOT_TOKEN or not CHAT_ID:
        print("[TELEGRAM] Skipped: set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID")
        return
    _send_photo(snap, caption=msg[:200])
    _send_message(msg)
    if lat != 0.0 or lon != 0.0:
        _send_location(lat, lon)

# ════════════════════════════════════════════════════════════
#  HELPERS
# ════════════════════════════════════════════════════════════
def save_snapshot(frame, label):
    ts   = time.strftime("%Y%m%d_%H%M%S")
    path = SNAP_DIR / f"{label}_{ts}.jpg"
    cv2.imwrite(str(path), frame,
                [cv2.IMWRITE_JPEG_QUALITY, 90])
    return path

def log_detection(alert_type, name, weapon,
                  conf, lat, lon, holder_desc):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    row = [ts, alert_type, name, weapon,
           f"{conf:.3f}", lat, lon, holder_desc]
    write_header = not LOG_FILE.exists()
    with open(str(LOG_FILE), "a", newline="",
              encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow([
                "timestamp", "alert_type", "person",
                "weapon", "confidence", "lat", "lon",
                "holder_description"
            ])
        writer.writerow(row)

def _can_alert(key):
    now  = time.time()
    last = _last_alert.get(key, 0)
    if now - last > COOLDOWN:
        _last_alert[key] = now
        return True
    return False

def maps_link(lat, lon):
    return f"https://maps.google.com/?q={lat},{lon}"

# ════════════════════════════════════════════════════════════
#  FIND WHO IS HOLDING WEAPON
# ════════════════════════════════════════════════════════════
def find_weapon_holder(weapon_track, face_tracks, frame_w=640, frame_h=480):
    if not face_tracks:
        return None
    wx1, wy1, wx2, wy2 = [int(v) for v in weapon_track["bbox"]]
    wcx = (wx1 + wx2) // 2
    wcy = (wy1 + wy2) // 2
    MAX_DIST = frame_w * 0.40
    best_tid  = None
    best_dist = float("inf")
    for tid, track in face_tracks.items():
        fx1, fy1, fx2, fy2 = [int(v) for v in track["bbox"]]
        body_x1 = fx1 - (fx2 - fx1)
        body_y1 = fy1
        body_x2 = fx2 + (fx2 - fx1)
        body_y2 = fy2 + (fy2 - fy1) * 3
        overlap = (wx2 > body_x1 and wx1 < body_x2 and
                   wy2 > body_y1 and wy1 < body_y2)
        if overlap:
            return track
        fcx = (fx1 + fx2) // 2
        fcy = (fy1 + fy2) // 2
        dist = ((wcx - fcx) ** 2 + (wcy - fcy) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_tid  = tid
    if best_tid is not None and best_dist <= MAX_DIST:
        return face_tracks[best_tid]
    return None

def describe_holder(face_track, weapon_track):
    name  = face_track.get("name","Unknown") if face_track else "Unknown"
    score = face_track.get("score",0.0)      if face_track else 0.0
    cls   = weapon_track.get("cls","weapon")
    fconf = weapon_track.get("final_conf",0.0)
    if name != "Unknown":
        return (f"{name} (confidence:{score:.2f}) is holding a {cls} "
                f"(threat confidence:{fconf:.2f})")
    return (f"Unknown person is holding a {cls} "
            f"(threat confidence:{fconf:.2f}). Identity unverified.")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 1 — KNOWN PERSON
# ════════════════════════════════════════════════════════════
def alert_known_person(frame, name, score, lat, lon):
    key = f"known_{name}"
    if not _can_alert(key): return
    snap = save_snapshot(frame, f"known_{name}")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link = maps_link(lat, lon)
    _push_ui("KNOWN", name, "none", score, lat, lon, snap)
    log_detection("KNOWN", name, "none", score, lat, lon,
                  f"{name} detected, no weapon")
    msg = (f"🟢 <b>KNOWN PERSON DETECTED</b>\n\n"
           f"<b>Time      :</b> {ts}\n"
           f"<b>Person    :</b> {name}\n"
           f"<b>Confidence:</b> {score:.2f}\n"
           f"<b>Status    :</b> No weapon detected\n\n"
           f"<b>Location  :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] Known: {name}")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 2 — KNOWN WITH WEAPON
# ════════════════════════════════════════════════════════════
def alert_known_with_weapon(frame, face_track, weapon_track, lat, lon):
    name = face_track.get("name","Unknown")
    key  = f"known_weapon_{name}"
    if not _can_alert(key): return
    snap   = save_snapshot(frame, f"known_weapon_{name}")
    ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link   = maps_link(lat, lon)
    holder = describe_holder(face_track, weapon_track)
    cls    = weapon_track.get("cls","weapon")
    fconf  = weapon_track.get("final_conf",0.0)
    score  = face_track.get("score",0.0)
    votes  = weapon_track.get("votes","?")
    _push_ui("KNOWN_WEAPON", name, cls, fconf, lat, lon, snap)
    log_detection("KNOWN_WEAPON", name, cls, fconf, lat, lon, holder)
    msg = (f"🟡 <b>KNOWN PERSON WITH WEAPON</b>\n\n"
           f"<b>Time        :</b> {ts}\n"
           f"<b>Person      :</b> {name}\n"
           f"<b>Face conf   :</b> {score:.2f}\n"
           f"<b>Weapon      :</b> {cls.upper()}\n"
           f"<b>Threat conf :</b> {fconf:.2f}\n"
           f"<b>Votes       :</b> {votes}\n\n"
           f"<b>Description :</b>\n{holder}\n\n"
           f"<b>Location    :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] Known+weapon: {name} {cls}")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 3 — UNKNOWN WITH WEAPON
# ════════════════════════════════════════════════════════════
def alert_unknown_with_weapon(frame, face_track, weapon_track, lat, lon):
    key = f"unknown_weapon_{int(time.time()//30)}"
    if not _can_alert(key): return
    snap   = save_snapshot(frame, "unknown_weapon")
    ts     = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link   = maps_link(lat, lon)
    holder = describe_holder(face_track, weapon_track)
    cls    = weapon_track.get("cls","weapon")
    fconf  = weapon_track.get("final_conf",0.0)
    votes  = weapon_track.get("votes","?")
    _push_ui("UNKNOWN_WEAPON", "Unknown", cls, fconf, lat, lon, snap)
    log_detection("UNKNOWN_WEAPON", "Unknown", cls, fconf, lat, lon, holder)
    msg = (f"🔴 <b>UNKNOWN PERSON WITH WEAPON — THREAT</b>\n\n"
           f"<b>Time        :</b> {ts}\n"
           f"<b>Person      :</b> UNKNOWN — not in database\n"
           f"<b>Weapon      :</b> {cls.upper()}\n"
           f"<b>Threat conf :</b> {fconf:.2f}\n"
           f"<b>Votes       :</b> {votes}\n\n"
           f"<b>Description :</b>\n{holder}\n\n"
           f"⚠️ <b>ACTION REQUIRED</b>\n\n"
           f"<b>Location    :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] Unknown+weapon: {cls}")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 4 — CROWD
# ════════════════════════════════════════════════════════════
def alert_crowd(frame, count, lat=0.0, lon=0.0):
    key = f"crowd_{int(time.time()//15)}"
    if not _can_alert(key): return
    snap = save_snapshot(frame, "crowd")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link = maps_link(lat, lon)
    _push_ui("CROWD", f"{count}_people", "none", 1.0, lat, lon, snap)
    log_detection("CROWD", f"{count}_people", "none", 1.0, lat, lon,
                  f"Crowd of {count} detected")
    msg = (f"👥 <b>CROWD ALERT</b>\n\n"
           f"<b>Time      :</b> {ts}\n"
           f"<b>People    :</b> {count} detected\n"
           f"<b>Threshold :</b> 8 people\n"
           f"<b>Status    :</b> ⚠️ Crowd limit exceeded\n\n"
           f"<b>Location  :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] Crowd: {count} people")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 5 — PLATE DETECTED
# ════════════════════════════════════════════════════════════
def alert_plate_detected(frame, plate, vehicle_cls, lat=0.0, lon=0.0):
    key = f"plate_{plate}"
    if not _can_alert(key): return
    snap = save_snapshot(frame, f"plate_{plate}")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link = maps_link(lat, lon)
    _push_ui("PLATE_DETECTED", plate, vehicle_cls, 1.0, lat, lon, snap)
    log_detection("PLATE_DETECTED", plate, vehicle_cls, 1.0, lat, lon,
                  f"Plate {plate} on {vehicle_cls}")
    msg = (f"🚗 <b>VEHICLE PLATE DETECTED</b>\n\n"
           f"<b>Time      :</b> {ts}\n"
           f"<b>Plate     :</b> <code>{plate}</code>\n"
           f"<b>Vehicle   :</b> {vehicle_cls.upper()}\n"
           f"<b>Status    :</b> Plate identified\n\n"
           f"<b>Location  :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] Plate: {plate}")

# ════════════════════════════════════════════════════════════
#  ALERT TYPE 6 — NO PLATE
# ════════════════════════════════════════════════════════════
def alert_no_plate(frame, vehicle_cls, lat=0.0, lon=0.0):
    key = f"noplate_{int(time.time()//15)}"
    if not _can_alert(key): return
    snap = save_snapshot(frame, "no_plate")
    ts   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    link = maps_link(lat, lon)
    _push_ui("NO_PLATE", "Unknown", vehicle_cls, 1.0, lat, lon, snap)
    log_detection("NO_PLATE", "Unknown", vehicle_cls, 1.0, lat, lon,
                  f"No plate on {vehicle_cls}")
    msg = (f"⚠️ <b>UNIDENTIFIED VEHICLE</b>\n\n"
           f"<b>Time      :</b> {ts}\n"
           f"<b>Vehicle   :</b> {vehicle_cls.upper()}\n"
           f"<b>Plate     :</b> NOT DETECTED\n"
           f"<b>Status    :</b> ⚠️ No plate found\n\n"
           f"<b>Location  :</b>\n"
           f"  Lat : {lat:.6f}\n  Lon : {lon:.6f}\n  Map : {link}")
    _telegram_worker(_send_all, snap, msg, lat, lon)
    print(f"[ALERT] No plate on {vehicle_cls}")

# ════════════════════════════════════════════════════════════
#  MASTER ALERT DISPATCHER
# ════════════════════════════════════════════════════════════
def process_alerts(frame, face_tracks, weapon_tracks, lat=0.0, lon=0.0):
    fh, fw = frame.shape[:2]
    confirmed_weapons = {
        tid:t for tid,t in weapon_tracks.items()
        if t.get("confirmed", False)
    }
    for wtid,wtrack in confirmed_weapons.items():
        holder = find_weapon_holder(wtrack, face_tracks, fw, fh)
        if holder is not None:
            name = holder.get("name","Unknown")
            if name != "Unknown":
                alert_known_with_weapon(frame, holder, wtrack, lat, lon)
            else:
                alert_unknown_with_weapon(frame, holder, wtrack, lat, lon)
        else:
            alert_unknown_with_weapon(frame, None, wtrack, lat, lon)
    for tid,track in face_tracks.items():
        name = track.get("name","Unknown")
        if name == "Unknown": continue
        has_weapon = any(
            find_weapon_holder(wt, {tid:track}, fw, fh) is not None
            for wt in confirmed_weapons.values()
        )
        if not has_weapon:
            alert_known_person(frame, name,
                               track.get("score",0.0), lat, lon)

# ════════════════════════════════════════════════════════════
#  TEST
# ════════════════════════════════════════════════════════════
def test_alerts():
    print("[TEST] Sending test alert...")
    _send_message("✅ <b>DroneSecurityBot online</b>\nFace + Weapon + Crowd + Vehicle detection active.")
    print("[TEST] Done. Check Telegram.")

if __name__ == "__main__":
    test_alerts()