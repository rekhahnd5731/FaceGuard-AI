# Changelog

All notable changes to FaceGuard are documented here.

## [2.0.0] - 2026-04-05

### Added
- **Anti-spoofing**: LBP texture analysis rejects printed photos and screens
- **Multi-face detection**: warns when extra people are visible in frame (shoulder-surfing protection)
- **Confidence smoothing**: rolling average over 6 frames eliminates flickering false alarms
- **Eye detection**: counts eyes as liveness hint, shown as indicator dot on face box
- **Model versioning**: `MODEL_VERSION` field in saved data — detects stale models on load
- **Alert history**: `MonitorThread` now stores last 50 unauthorized access events with timestamps
- **Shoulder-surf callback**: new `on_shoulder_surf` hook in `MonitorThread`
- **Typed settings getters**: `Settings.get_int()`, `get_float()`, `get_bool()`
- **Settings export/import**: `Settings.export_json()` / `import_json()` for backup
- **New settings keys**: `liveness_threshold`, `shoulder_surf_alert`, `enroll_samples_needed`, `theme`
- **Improved augmentation**: 7 augmented variants per sample (added ±5° rotation)
- **Safe callbacks**: all monitor callbacks wrapped in try/except to prevent thread crashes
- MIT License added

### Changed
- `DetectionResult` now includes `all_faces`, `unauthorized_count`, `liveness_ok` fields
- `FaceInfo` dataclass replaces raw tuples for per-face data
- `annotate_frame` draws all detected faces (not just the primary)
- `monitor._evaluate` now checks for shoulder-surfing even when owner is present

### Fixed
- Model loading no longer crashes on missing `model_version` key (backward-compatible)

---

## [1.0.0] - 2026-03-31

### Initial release
- Face enrollment with LBPH recognizer
- Background monitoring thread
- Windows workstation auto-lock via `ctypes.windll.user32.LockWorkStation()`
- CustomTkinter dark-theme GUI
- CLAHE preprocessing for varied lighting
- Dual Haar cascade (frontal + alt) for robustness
- Camera backend auto-selection (DirectShow → MSMF → Auto)
- Persistent JSON settings
- Rotating log file
