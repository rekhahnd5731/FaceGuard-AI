"""
lock_system.py — Windows 11 workstation lock via ctypes.
Gracefully stubs on non-Windows (for dev/testing).
"""

import ctypes
import threading
import time
import platform
import logging
from typing import Callable, Optional

logger = logging.getLogger("FaceGuard.Lock")

# Only import windll on Windows
if platform.system() == "Windows":
    user32 = ctypes.windll.user32
else:
    user32 = None


class LockSystem:
    def __init__(
        self,
        on_countdown_tick: Optional[Callable[[int, str], None]] = None,
        on_locked:         Optional[Callable[[str], None]] = None,
        on_cancelled:      Optional[Callable[[], None]] = None,
    ):
        self.on_countdown_tick = on_countdown_tick
        self.on_locked         = on_locked
        self.on_cancelled      = on_cancelled
        self._thread: Optional[threading.Thread] = None
        self._cancel  = threading.Event()
        self.is_counting = False
        self.is_locked   = False

    def start_countdown(self, reason: str, seconds: int = 5):
        if self.is_counting or self.is_locked:
            return
        self.is_counting = True
        self._cancel.clear()
        self._thread = threading.Thread(
            target=self._worker, args=(reason, seconds), daemon=True)
        self._thread.start()
        logger.warning(f"Lock countdown: {seconds}s — {reason}")

    def cancel(self):
        if not self.is_counting:
            return
        self._cancel.set()
        self.is_counting = False
        logger.info("Countdown cancelled.")
        if self.on_cancelled:
            self.on_cancelled()

    def unlock_state(self):
        self.is_locked   = False
        self.is_counting = False

    def _worker(self, reason: str, seconds: int):
        for remaining in range(seconds, 0, -1):
            if self._cancel.is_set():
                self.is_counting = False
                return
            if self.on_countdown_tick:
                self.on_countdown_tick(remaining, reason)
            time.sleep(1)
        if not self._cancel.is_set():
            self.is_counting = False
            self._do_lock(reason)

    def _do_lock(self, reason: str):
        self.is_locked = True
        logger.warning(f"LOCKING: {reason}")
        if user32 is not None:
            try:
                user32.LockWorkStation()
            except Exception as e:
                logger.error(f"LockWorkStation() failed: {e}")
        else:
            logger.info("(Non-Windows: lock simulated)")
        if self.on_locked:
            self.on_locked(reason)
