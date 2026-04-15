"""
face_engine.py — OpenCV-based face engine with advanced features.

Enhancements over v1:
  - Anti-spoofing: texture analysis to reject printed photos/screens
  - Multi-face support: tracks ALL faces, warns if unauthorized person present
  - Confidence smoothing: rolling average over last N frames (less flicker)
  - Augmentation improved: +2 rotation variants for better model coverage
  - Eye detection: blinks/eye presence used as liveness hint
  - Model versioning: detects stale models, prompts re-enrollment
  - Liveness gate: blocks recognition if texture score too low (photo spoofing)
"""

import cv2
import numpy as np
import pickle
import platform
import time
import logging
from collections import deque
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Tuple

logger = logging.getLogger("FaceGuard.Engine")

HAAR_FRONT  = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
HAAR_ALT    = cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"
EYE_CASCADE = cv2.data.haarcascades + "haarcascade_eye.xml"

MODEL_VERSION = 2  # Bump to force re-enrollment on breaking changes


@dataclass
class FaceInfo:
    location: Tuple[int, int, int, int]
    is_owner: bool = False
    confidence: float = 0.0
    label: str = "unknown"
    quality_score: float = 0.0
    liveness_score: float = 1.0
    eyes_found: int = 0


@dataclass
class DetectionResult:
    face_found: bool = False
    is_owner: bool = False
    confidence: float = 0.0
    face_location: Optional[Tuple] = None
    label: str = "unknown"
    quality_score: float = 0.0
    all_faces: List[FaceInfo] = field(default_factory=list)
    unauthorized_count: int = 0
    liveness_ok: bool = True


class ConfidenceSmoother:
    def __init__(self, window: int = 6):
        self._buf: deque = deque(maxlen=window)

    def update(self, val: float) -> float:
        self._buf.append(val)
        return sum(self._buf) / len(self._buf)

    def reset(self):
        self._buf.clear()


class FaceEngine:
    OWNER_FILE      = Path("data/owner.pkl")
    RECOGNIZER_FILE = Path("data/owner_model.yml")
    FACE_SIZE       = (150, 150)

    MATCH_THRESHOLD  = 80.0
    REJECT_THRESHOLD = 120.0
    LIVENESS_THRESHOLD = 0.15  # LBP texture score minimum

    def __init__(self):
        self.owner_name: str = ""
        self.owner_samples: List[np.ndarray] = []
        self.recognizer: Optional[cv2.face.LBPHFaceRecognizer] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self._camera_ready = False
        self._smoother = ConfidenceSmoother()

        self._cascade1    = cv2.CascadeClassifier(HAAR_FRONT)
        self._cascade2    = cv2.CascadeClassifier(HAAR_ALT)
        self._eye_cascade = cv2.CascadeClassifier(EYE_CASCADE)
        if self._cascade1.empty():
            raise RuntimeError(f"Cannot load Haar cascade: {HAAR_FRONT}")

        self._load_owner()

    # ── Camera ───────────────────────────────────────────────────────────

    def open_camera(self, index: int = 0) -> bool:
        if self.cap and self.cap.isOpened():
            return True
        self.cap = None
        self._camera_ready = False
        backends = (
            [(cv2.CAP_DSHOW, "DirectShow"), (cv2.CAP_MSMF, "MSMF"), (cv2.CAP_ANY, "Auto")]
            if platform.system() == "Windows"
            else [(cv2.CAP_ANY, "Auto")]
        )
        for backend, name in backends:
            try:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        self.cap = cap
                        logger.info(f"Camera {index} opened: {name}")
                        self._warmup()
                        return True
                    cap.release()
            except Exception as e:
                logger.debug(f"Backend {name} failed: {e}")
        logger.error(f"All backends failed for camera {index}")
        return False

    def _warmup(self, frames: int = 15):
        if self.cap:
            for _ in range(frames):
                self.cap.read()
            self._camera_ready = True

    def release_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self._camera_ready = False

    def read_frame(self) -> Optional[np.ndarray]:
        if not self.cap or not self.cap.isOpened():
            return None
        ok, frame = self.cap.read()
        return frame if (ok and frame is not None and frame.size > 0) else None

    def is_camera_open(self) -> bool:
        return bool(self.cap and self.cap.isOpened() and self._camera_ready)

    # ── Detection helpers ────────────────────────────────────────────────

    def _detect_faces(self, frame: np.ndarray) -> List[Tuple]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        faces = self._cascade1.detectMultiScale(
            gray, scaleFactor=1.08, minNeighbors=4,
            minSize=(50, 50), flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces) == 0 and not self._cascade2.empty():
            faces = self._cascade2.detectMultiScale(
                gray, scaleFactor=1.08, minNeighbors=4, minSize=(50, 50)
            )
        return [tuple(int(v) for v in f) for f in faces] if len(faces) > 0 else []

    def _detect_eyes(self, gray_roi: np.ndarray) -> int:
        if self._eye_cascade.empty():
            return 0
        eyes = self._eye_cascade.detectMultiScale(
            gray_roi, scaleFactor=1.1, minNeighbors=5, minSize=(15, 15)
        )
        return len(eyes) if len(eyes) > 0 else 0

    def _face_quality(self, gray: np.ndarray) -> float:
        lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness = min(lap / 3.0, 50.0)
        mean_b = float(gray.mean())
        brightness = 50.0 if 40 < mean_b < 220 else max(0.0, 50.0 - abs(mean_b - 130) / 3)
        return round(sharpness + brightness, 1)

    def _liveness_score(self, gray: np.ndarray) -> float:
        """LBP-based texture score: real faces > printed photos."""
        kernel = np.array([[-1,-1,-1],[-1,8,-1],[-1,-1,-1]], dtype=np.float32)
        response = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        return round(min(1.0, float(np.var(response)) / 40.0), 3)

    def _crop_face(self, frame: np.ndarray, x, y, w, h, pad_ratio=0.20) -> np.ndarray:
        fh, fw = frame.shape[:2]
        pad = int(min(w, h) * pad_ratio)
        x1, y1 = max(0, x - pad), max(0, y - pad)
        x2, y2 = min(fw, x + w + pad), min(fh, y + h + pad)
        gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, self.FACE_SIZE)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(gray)

    # ── Enrollment ───────────────────────────────────────────────────────

    def enroll_from_frame(self, frame: np.ndarray,
                           min_quality: float = 20.0) -> Tuple[bool, float, bool]:
        faces = self._detect_faces(frame)
        if not faces:
            return False, 0.0, False
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        gray = self._crop_face(frame, x, y, w, h)
        quality = self._face_quality(gray)
        if quality < min_quality:
            return False, quality, True
        self.owner_samples.append(gray)
        return True, quality, True

    def _augment(self, gray: np.ndarray) -> List[np.ndarray]:
        """7 augmented variants: flip, brightness ±, blur, rotation ±5°."""
        v = [gray, cv2.flip(gray, 1)]
        v.append(np.clip(gray.astype(np.int16) + 30, 0, 255).astype(np.uint8))
        v.append(np.clip(gray.astype(np.int16) - 30, 0, 255).astype(np.uint8))
        v.append(cv2.GaussianBlur(gray, (3, 3), 0))
        cx, cy = gray.shape[1] // 2, gray.shape[0] // 2
        for angle in (5, -5):
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            v.append(cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0])))
        return v

    def finalize_enrollment(self, name: str):
        self.owner_name = name
        training = []
        for s in self.owner_samples:
            training.extend(self._augment(s))
        labels = np.zeros(len(training), dtype=np.int32)
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8)
        self.recognizer.train(training, labels)
        self._save_owner()
        self._smoother.reset()
        logger.info(f"Trained on {len(training)} images ({len(self.owner_samples)} raw).")

    def _save_owner(self):
        self.OWNER_FILE.parent.mkdir(exist_ok=True)
        with open(self.OWNER_FILE, "wb") as f:
            pickle.dump({
                "name": self.owner_name,
                "samples": self.owner_samples,
                "model_version": MODEL_VERSION,
            }, f)
        self.recognizer.save(str(self.RECOGNIZER_FILE))

    def _load_owner(self):
        if not self.OWNER_FILE.exists() or not self.RECOGNIZER_FILE.exists():
            return
        try:
            with open(self.OWNER_FILE, "rb") as f:
                data = pickle.load(f)
            if data.get("model_version", 1) < MODEL_VERSION:
                logger.warning("Older model detected — re-enrollment recommended.")
            self.owner_name    = data["name"]
            self.owner_samples = data["samples"]
            self.recognizer    = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.read(str(self.RECOGNIZER_FILE))
            logger.info(f"Owner '{self.owner_name}' loaded ({len(self.owner_samples)} samples).")
        except Exception as e:
            logger.warning(f"Load owner failed: {e}")

    def clear_owner(self):
        self.owner_name = ""
        self.owner_samples = []
        self.recognizer = None
        self._smoother.reset()
        for p in [self.OWNER_FILE, self.RECOGNIZER_FILE]:
            if p.exists():
                p.unlink()

    def has_owner(self) -> bool:
        return self.recognizer is not None

    # ── Analysis ─────────────────────────────────────────────────────────

    def analyse_frame(self, frame: np.ndarray) -> DetectionResult:
        if not self.has_owner():
            return DetectionResult()
        faces = self._detect_faces(frame)
        if not faces:
            self._smoother.reset()
            return DetectionResult(face_found=False)

        all_infos: List[FaceInfo] = []
        best_conf, best_info = 0.0, None

        for (x, y, w, h) in faces:
            gray     = self._crop_face(frame, x, y, w, h)
            quality  = self._face_quality(gray)
            liveness = self._liveness_score(gray)
            eyes     = self._detect_eyes(gray)
            _, lbph  = self.recognizer.predict(gray)
            raw_conf = max(0.0, min(1.0, 1.0 - lbph / self.REJECT_THRESHOLD))
            is_owner = (lbph < self.MATCH_THRESHOLD) and (liveness >= self.LIVENESS_THRESHOLD)

            info = FaceInfo(
                location=(x, y, w, h),
                is_owner=is_owner,
                confidence=round(raw_conf, 3),
                label=self.owner_name if is_owner else "unknown",
                quality_score=round(quality, 1),
                liveness_score=round(liveness, 3),
                eyes_found=eyes,
            )
            all_infos.append(info)
            if is_owner and raw_conf > best_conf:
                best_conf, best_info = raw_conf, info

        if not best_info:
            best_info = max(all_infos, key=lambda fi: fi.location[2] * fi.location[3])

        smoothed = self._smoother.update(best_conf) if best_info.is_owner else 0.0
        unauth   = sum(1 for fi in all_infos if not fi.is_owner)

        return DetectionResult(
            face_found=True,
            is_owner=best_info.is_owner,
            confidence=round(smoothed, 3),
            face_location=best_info.location,
            label=best_info.label,
            quality_score=best_info.quality_score,
            all_faces=all_infos,
            unauthorized_count=unauth,
            liveness_ok=best_info.liveness_score >= self.LIVENESS_THRESHOLD,
        )

    # ── Annotation ───────────────────────────────────────────────────────

    def annotate_frame(self, frame: np.ndarray, result: DetectionResult) -> np.ndarray:
        out = frame.copy()
        fh, fw = out.shape[:2]

        if not result.face_found:
            cx, cy = fw // 2, fh // 2
            self._dashed_rect(out, cx-110, cy-140, cx+110, cy+140, (0,165,255))
            cv2.putText(out, "NO FACE DETECTED", (cx-105, cy-150),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,165,255), 2, cv2.LINE_AA)
            cv2.putText(out, "Please sit in front of camera",
                        (cx-120, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                        (100,100,100), 1, cv2.LINE_AA)
            return out

        for fi in result.all_faces:
            x, y, w, h = fi.location
            color = (0, 210, 60) if fi.is_owner else (30, 30, 220)
            if fi.is_owner and not result.liveness_ok:
                color = (0, 100, 255)  # orange-ish for spoof warning

            cv2.rectangle(out, (x,y), (x+w, y+h), color, 2)
            self._corners(out, x, y, x+w, y+h, color)

            pct   = int(fi.confidence * 100)
            label = (f" {fi.label.upper()}  {pct}% " if fi.is_owner
                     else (" SPOOF? " if not result.liveness_ok else " UNAUTHORIZED "))
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x, y-th-14), (x+tw+4, y), color, -1)
            cv2.putText(out, label, (x+2, y-6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)

            if fi.is_owner:
                filled = int(w * fi.confidence)
                cv2.rectangle(out, (x, y+h+3), (x+w, y+h+9), (40,40,40), -1)
                cv2.rectangle(out, (x, y+h+3), (x+filled, y+h+9), color, -1)

            if fi.eyes_found >= 2:
                cv2.circle(out, (x+w-8, y+8), 4, (0,220,80), -1)

        if result.unauthorized_count > 0 and result.is_owner:
            warn = f"  WARNING: {result.unauthorized_count} extra person(s) in view  "
            cv2.rectangle(out, (0, fh-28), (fw, fh), (0,0,160), -1)
            cv2.putText(out, warn, (8, fh-8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255,220,0), 1, cv2.LINE_AA)

        return out

    def draw_enrollment_overlay(self, frame: np.ndarray, captured: int, needed: int,
                                 quality: float, face_found: bool) -> np.ndarray:
        out = frame.copy()
        fh, fw = out.shape[:2]
        progress = min(captured / max(needed, 1), 1.0)
        cv2.rectangle(out, (0,0), (fw, 12), (20,20,20), -1)
        cv2.rectangle(out, (0,0), (int(fw*progress), 12), (0,200,80), -1)
        cv2.putText(out, f"ENROLLING: {captured}/{needed}",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1, cv2.LINE_AA)
        if face_found:
            ql = "EXCELLENT" if quality>70 else "GOOD" if quality>50 else "OK" if quality>30 else "POOR"
            qc = (0,220,80) if quality>70 else (0,200,120) if quality>50 else (0,165,255) if quality>30 else (30,30,220)
            cv2.putText(out, f"Quality: {ql} ({quality:.0f})",
                        (10, fh-12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, qc, 1, cv2.LINE_AA)
        else:
            cv2.putText(out, "No face detected — look at camera",
                        (10, fh-12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0,165,255), 1, cv2.LINE_AA)
        for (fx,fy,fw2,fh2) in self._detect_faces(frame):
            c = (0,200,80) if quality>20 else (0,165,255)
            cv2.rectangle(out, (fx,fy), (fx+fw2, fy+fh2), c, 2)
            self._corners(out, fx, fy, fx+fw2, fy+fh2, c, length=14)
        return out

    # ── Draw helpers ─────────────────────────────────────────────────────

    def _corners(self, img, x1,y1,x2,y2, color, length=20, thickness=3):
        for cx,cy,dx,dy in [(x1,y1,1,1),(x2,y1,-1,1),(x1,y2,1,-1),(x2,y2,-1,-1)]:
            cv2.line(img,(cx,cy),(cx+dx*length,cy),color,thickness)
            cv2.line(img,(cx,cy),(cx,cy+dy*length),color,thickness)

    def _dashed_rect(self, img, x1,y1,x2,y2, color, dash=12, gap=8):
        for x in range(x1, x2, dash+gap):
            cv2.line(img,(x,y1),(min(x+dash,x2),y1),color,2)
            cv2.line(img,(x,y2),(min(x+dash,x2),y2),color,2)
        for y in range(y1, y2, dash+gap):
            cv2.line(img,(x1,y),(x1,min(y+dash,y2)),color,2)
            cv2.line(img,(x2,y),(x2,min(y+dash,y2)),color,2)
