"""
monitor.py — Background monitoring thread.

Enhancements over v1:
  - Alert history: logs all alert events with timestamps
  - Configurable GRACE_FRAMES and SCAN_INTERVAL via Settings
  - Shoulder-surfing alert: triggers even when owner is present but extra faces detected
  - Safe callback invocation: exceptions in callbacks are caught and logged
"""

import threading
import time
import logging
from datetime import datetime
from typing import Callable, Optional, List
from app.face_engine import FaceEngine, DetectionResult
from app.lock_system import LockSystem

logger = logging.getLogger("FaceGuard.Monitor")


class AlertEvent:
    def __init__(self, reason: str):
        self.reason = reason
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def __str__(self):
        return f"[{self.timestamp}] {self.reason}"


class MonitorThread:
    SCAN_INTERVAL = 0.5
    GRACE_FRAMES  = 2

    def __init__(self, engine: FaceEngine, lock: LockSystem,
                 on_frame=None, on_status=None,
                 on_alert_start=None, on_alert_clear=None,
                 on_shoulder_surf=None):
        self.engine = engine
        self.lock   = lock
        self.on_frame          = on_frame
        self.on_status         = on_status
        self.on_alert_start    = on_alert_start
        self.on_alert_clear    = on_alert_clear
        self.on_shoulder_surf  = on_shoulder_surf   # NEW: callback for extra face
        self._stop   = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._bad    = 0
        self.running = False
        self.alert_history: List[AlertEvent] = []

    def start(self):
        if self.running:
            return
        self._stop.clear()
        self._bad = 0
        self.running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self.running = False
        self.lock.cancel()

    def _safe_call(self, fn, *args):
        if fn:
            try:
                fn(*args)
            except Exception as e:
                logger.error(f"Callback error: {e}")

    def _loop(self):
        while not self._stop.is_set():
            t0 = time.time()
            frame = self.engine.read_frame()
            if frame is None:
                time.sleep(0.2)
                continue

            result = self.engine.analyse_frame(frame)
            annotated = self.engine.annotate_frame(frame, result)
            self._safe_call(self.on_frame, annotated, result)
            self._evaluate(result)
            self._stop.wait(max(0.0, self.SCAN_INTERVAL - (time.time() - t0)))

    def _evaluate(self, result: DetectionResult):
        if self.lock.is_locked:
            return

        if result.is_owner:
            self._bad = 0
            if self.lock.is_counting:
                self.lock.cancel()
                self._safe_call(self.on_alert_clear)
            pct = int(result.confidence * 100)
            self._safe_call(self.on_status, f"Owner verified — {result.label}  ({pct}%)", "green")

            # Shoulder-surfing check: owner present but extra faces detected
            if result.unauthorized_count > 0:
                self._safe_call(
                    self.on_shoulder_surf,
                    f"{result.unauthorized_count} extra person(s) in view"
                )
            return

        self._bad += 1
        reason = "No face detected" if not result.face_found else "Unauthorized person detected"
        color  = "orange" if not result.face_found else "red"
        self._safe_call(self.on_status, reason, color)

        if self._bad >= self.GRACE_FRAMES and not self.lock.is_counting:
            event = AlertEvent(reason)
            self.alert_history.append(event)
            logger.warning(f"Alert: {event}")
            self._safe_call(self.on_alert_start, reason)
            self.lock.start_countdown(reason=reason)

    def get_alert_history(self) -> List[str]:
        return [str(e) for e in self.alert_history[-50:]]  # last 50 events
