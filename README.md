<div align="center">

# 🛡️ FaceGuard

**AI-powered face authentication & auto-lock for Windows**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.8%2B-yellow.svg)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-lightgrey.svg)](https://microsoft.com/windows)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org)

FaceGuard watches your webcam in the background. The moment an **unauthorized face** appears — or the authorized user steps away — it starts a countdown and **locks your workstation** automatically.

No dlib. No CMake. No Visual C++. Just `pip install -r requirements.txt` and run.

![FaceGuard Demo](assets/demo.gif)

</div>

---

## ✨ Features

| Feature | Details |
|---|---|
| 🔐 **Face Authentication** | LBPH recognizer trained on your face — runs fully offline |
| ⚡ **Auto-Lock** | Locks Windows workstation when unauthorized face detected |
| 👁️ **Anti-Spoofing** | LBP texture analysis rejects printed photos & screens |
| 👥 **Multi-Face Detection** | Warns when extra people are visible (shoulder-surfing) |
| 📈 **Confidence Smoothing** | Rolling average over 6 frames — no flickering false alarms |
| 🌓 **Lighting Adaptive** | CLAHE preprocessing for varied room lighting |
| 🔄 **Data Augmentation** | 7 augmented variants per sample (flip, brightness, rotation, blur) |
| 🧩 **Model Versioning** | Detects stale models and prompts re-enrollment on updates |
| ⚙️ **Persistent Settings** | Lock delay, camera index, grace frames, liveness threshold |
| 📋 **Alert History** | Logs last 50 unauthorized access attempts with timestamps |

---

## 📋 Requirements

- Windows 10 / 11 (auto-locks via `LockWorkStation` API)
- Python 3.8+
- Webcam

> **Linux/macOS**: Runs for development/testing — lock action is simulated (no actual OS lock).

---

## 🚀 Quick Start

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/faceguard.git
cd faceguard

# 2. Install dependencies (no CMake, no Visual C++ needed!)
pip install -r requirements.txt

# 3. Run
python main.py
```

### First-time setup

1. Click **Enroll Owner** in the app
2. Enter your name and look at the camera
3. Hold still while 5 samples are captured
4. Click **Start Monitoring**

FaceGuard will now watch your webcam and lock your PC if it detects an unauthorized person.

---

## 🗂️ Project Structure

```
faceguard/
├── main.py                  # Entry point — dependency check + launch
├── requirements.txt
├── LICENSE                  # MIT
│
├── app/
│   ├── face_engine.py       # Detection, recognition, anti-spoofing, annotation
│   ├── monitor.py           # Background monitoring thread + alert history
│   ├── lock_system.py       # Countdown + Windows workstation lock
│   └── gui.py               # CustomTkinter dark-theme UI
│
├── utils/
│   ├── settings.py          # Persistent JSON settings with typed getters
│   └── logger_setup.py      # Rotating file + console logging
│
├── data/                    # Created at runtime — gitignored
│   ├── owner.pkl            # Enrolled face samples
│   ├── owner_model.yml      # Trained LBPH model
│   └── settings.json        # User settings
│
└── logs/
    └── faceguard.log        # Rotating log file
```

---

## ⚙️ How It Works

```
Webcam frame
     │
     ▼
Haar Cascade Face Detection (+ CLAHE preprocessing)
     │
     ├─ No face → orange status → grace frames → countdown → lock
     │
     └─ Face found
           │
           ├─ Liveness check (LBP texture score)
           │     └─ Low score → "SPOOF?" warning
           │
           ├─ LBPH Recognition (confidence smoothed over 6 frames)
           │     ├─ Owner match → green status, cancel any countdown
           │     └─ Unknown  → red status → grace frames → countdown → lock
           │
           └─ Multi-face check
                 └─ Extra faces → shoulder-surf warning overlay
```

---

## 🔧 Settings

Open the **Settings** panel in the app, or edit `data/settings.json` directly:

| Key | Default | Description |
|---|---|---|
| `lock_delay_seconds` | `5` | Seconds of countdown before locking |
| `grace_frames` | `2` | Unauthorized frames before countdown starts |
| `camera_index` | `0` | Webcam device index |
| `scan_interval_ms` | `500` | How often to run face analysis (ms) |
| `liveness_threshold` | `0.15` | Anti-spoofing sensitivity (0.0–1.0) |
| `shoulder_surf_alert` | `true` | Warn when extra faces are in view |
| `enroll_samples_needed` | `5` | Number of face samples for enrollment |

---

## 🔒 Privacy

- **All processing happens locally** — no images, frames, or biometric data ever leave your machine.
- Enrolled face data is stored in `data/` which is listed in `.gitignore` — it will never be accidentally committed.
- To delete all biometric data: click **Delete Owner** in the app, or manually delete `data/owner.pkl` and `data/owner_model.yml`.

---

## 🛠️ Contributing

Pull requests are welcome! For major changes, please open an issue first.

1. Fork the repo
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [OpenCV](https://opencv.org/) — Computer vision engine
- [CustomTkinter](https://github.com/TomSchimansky/CustomTkinter) — Modern Tkinter UI
- [Pillow](https://python-pillow.org/) — Image processing
