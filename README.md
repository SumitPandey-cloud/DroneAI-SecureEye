<div align="center">

<img src="https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python"/>
<img src="https://img.shields.io/badge/YOLOv8m-80.9%25_mAP-orange?style=for-the-badge"/>
<img src="https://img.shields.io/badge/InsightFace-Buffalo__L-green?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>

# DroneAI SecureEye

**Real-time AI-powered surveillance system combining face recognition,
weapon detection, and intelligent threat alerting — accessible from anywhere.**



</div>

---

## Overview

DroneAI SecureEye is a complete end-to-end surveillance platform built as a
final-year engineering project at **Symbiosis Institute of Technology, Pune**.
It runs entirely on consumer hardware (NVIDIA RTX 3050 4GB) and is accessible
remotely via a Cloudflare HTTPS tunnel.

| Metric | Value |
|--------|-------|
| Weapon Detection mAP@50 | **80.9%** |
| Face Recognition (Stationary) | **97.4%** |
| Face Recognition (Walking) | **91.2%** |
| Alert Latency (Web Popup) | **< 500ms** |
| Local FPS | **15–20 FPS** |
| Remote FPS (Tunnel) | **8–14 FPS** |
| Training Dataset | **22,257 images** |
| Hardware Cost | **< ₹80,000** |

---

## Features

- 🎯 **Real-time face recognition** using InsightFace Buffalo_L with ArcFace embeddings
- 🔫 **Multi-class weapon detection** — Gun, Knife, Rifle (YOLOv8m, custom trained)
- 🎥 **Multi-object tracking** with 8-state Kalman filter + ReIDStore gallery
- ⚡ **Instant threat alerts** via Telegram bot with GPS coordinates (<500ms)
- 🌐 **Remote web dashboard** — accessible globally via Cloudflare tunnel
- 🌙 **Night vision mode** — automatic CLAHE + gamma enhancement in low light
- 👥 **Crowd detection** — alerts when person count exceeds threshold
- 🚗 **Vehicle + license plate detection** — EasyOCR number plate reading
- 📊 **Analytics dashboard** — detection trends, alert history, statistics
- 🔒 **Session authentication** — secure login with Flask sessions

---

## System Architecture

┌─────────────────────────────────────────────────────────┐
│                    INPUT LAYER                          │
│   Camera (USB / Iriun App)  →  Frame Pipeline           │
└──────────────────────────┬──────────────────────────────┘
│
┌──────────────────────────▼──────────────────────────────┐
│              AI PROCESSING (RTX 3050 4GB)               │
│                                                         │
│  InsightFace  →  Recognition  →  Kalman    →  Shared    │
│  Buffalo_L       Cache+ReID      Tracker      State     │
│                                                         │
│  YOLOv8m  →  Multi-zoom  →  Weapon  →  Holder           │
│  Weapon       Confirm        Tracker    Detection       │
└──────────────────────────┬──────────────────────────────┘
│
┌──────────────────────────▼──────────────────────────────┐
│                   OUTPUT LAYER                          │
│   Flask API  →  Cloudflare Tunnel  →  Web Dashboard     │
│   Telegram Alerts  →  CSV Logger  →  GPS Pins           │
└─────────────────────────────────────────────────────────┘

---

## Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA 11.x (RTX 3050 or better)
- [Iriun Webcam](https://iriun.com/) app on phone (or any USB camera)
- Cloudflare account (for remote access)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/SumitPandey-cloud/DroneAI-SecureEye.git
cd DroneAI-SecureEye

# 2. Install dependencies
pip install -r requirement.txt

# 3. Add the weapon detection model
# Place weapon_best.pt in the data folder (see below), at weapon/models/weapon_best.pt

# 4. Set the logins (see Credentials below), then start the Flask server
python app.py

# 5. Start Cloudflare tunnel (optional, for remote access)
cloudflared.exe tunnel run YOUR_TUNNEL_NAME

# 6. Open browser
# Local:  http://localhost:5000
# Remote: https://your-domain.co.in
```

### Data folder

Photos, the face database, models, logs and snapshots are kept outside the code, in `Desktop/FaceSystem` in your home folder. To use another folder, set `SECUREEYE_HOME` to its full path before starting.

### Credentials

No passwords or keys are stored in the code. Set these environment variables before starting the server:

| Variable | Purpose |
|----------|---------|
| `SECUREEYE_USERS` | Dashboard logins, as `name:password,name:password`. Nobody can log in without it. |
| `FLASK_SECRET_KEY` | Signs login sessions. Use a long random value. |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Telegram alerts. Alerts are skipped if either is missing. |
| `ROBOFLOW_API_KEY` | Only needed for `download_plate_model.py`. |

Never commit real values.

---

## Documentation

### Enrolling a Person
1. Navigate to `/dataset`
2. Click **Add New Person** → enter name
3. Upload 5+ clear photos (different angles/lighting)
4. Click **Encode** — embeddings are extracted and stored

### Alert Types
| Type | Condition | Priority |
|------|-----------|----------|
| 🟢 KNOWN | Enrolled person, no weapon | Low |
| 🟡 KNOWN_WEAPON | Enrolled person + confirmed weapon | High |
| 🔴 UNKNOWN_WEAPON | Unknown person + confirmed weapon | Critical |

### API Endpoints
| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/video_feed` | GET | Live camera frame (Base64 JPEG) |
| `/api/alerts/latest` | GET | Latest alert (500ms polling) |
| `/api/detections` | GET | Current tracked targets |
| `/api/system/start` | POST | Start detection pipeline |
| `/api/system/stop` | POST | Stop detection pipeline |
| `/api/persons` | GET | List enrolled persons |

---

## Project Structure

```
DroneAI-SecureEye/
├── app.py                 # Flask app and pages
├── auth.py                # Login and logout
├── api.py                 # REST API
├── paths.py               # Location of the data folder
├── combined_run.py        # Main AI detection pipeline
├── alert_system.py        # Telegram + alert dispatch
├── shared_state.py        # Thread-safe frame/detection store
├── shared_alerts.py       # Sub-500ms alert cache
├── crowd_vehicle.py       # Crowd + vehicle detection
├── weapon_*.py            # Weapon data, training and detection
├── *.html                 # Page templates, used by app.py
├── tests/                 # Tests for the web app
├── requirement.txt
└── README.md
```

### Run the tests

The tests need no GPU, camera or model:

```bash
pip install flask numpy opencv-python pytest
python -m pytest
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Face Recognition | InsightFace Buffalo_L (ArcFace, ResNet-100) |
| Object Detection | YOLOv8m (custom trained, 22,257 images) |
| Tracking | OpenCV Kalman Filter (8-state) |
| GPU Runtime | ONNX Runtime CUDA + PyTorch |
| Web Backend | Flask 3.0 + Blueprint API |
| Remote Access | Cloudflare Tunnel (HTTP/2) |
| Alerts | Telegram Bot API |
| Frontend | HTML5 + Vanilla JS + Chart.js |

---

## Team

| Name | Role |
|------|------|
| Sumit Pandey | Lead Developer — AI Pipeline, Backend, Deployment |
| Saurabh Bihani | Hardware Engineer — Embedded Systems, UAV/Vehicle |
| Akalp Sarkar | CV Engineer — Dataset, Model Training |
| Swayam Patel | Systems Engineer — API, Frontend, Testing |

**Symbiosis Institute of Technology, Pune**
Department of Computer Science and Engineering — 2026

---

## Results

| Metric | Value |
|--------|-------|
| Weapon mAP@50 | 80.9% |
| Weapon Precision | 79.3% |
| Weapon Recall | 82.3% |
| Face Accuracy (stationary) | 97.4% |
| Face Accuracy (walking) | 91.2% |
| GPU Call Reduction (cache) | 71.7% |
| False Positive Reduction (multi-zoom) | 67.3% |

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgements

- [InsightFace](https://github.com/deepinsight/insightface) — face recognition framework
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — object detection
- [Roboflow Universe](https://universe.roboflow.com/) — weapon detection datasets
- [Cloudflare](https://developers.cloudflare.com/cloudflare-one/) — tunnel infrastructure









