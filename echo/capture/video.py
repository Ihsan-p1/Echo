"""ThreadedVideoCapture — always returns the LATEST frame (no buffer delay)."""

import threading
import time

import cv2
from colorama import Fore, Style


class ThreadedVideoCapture:
    """Reads MJPEG stream in a background thread to eliminate latency."""

    def __init__(self, src):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._lock = threading.Lock()
        self._frame = None
        self._ret = False
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        # Wait for first frame (up to 10s)
        for _ in range(100):
            if self._ret:
                break
            time.sleep(0.1)
        if not self._ret:
            print(f"{Fore.RED}[VIDEO]{Style.RESET_ALL} Warning: no frame received in 10s")

    def _reader(self):
        while self._running:
            ret, frame = self.cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame

    def read(self):
        with self._lock:
            if self._frame is not None:
                return self._ret, self._frame.copy()
            return False, None

    def isOpened(self):
        return self.cap.isOpened()

    def stop(self):
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()
