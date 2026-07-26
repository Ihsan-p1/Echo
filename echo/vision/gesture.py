"""Deterministic hand-gesture recognition via MediaPipe HandLandmarker."""

import threading

import cv2
import mediapipe as mp

from echo.config import HAND_LANDMARKER_PATH

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


class GestureDetector:
    """Deterministic gesture -> command mapping via MediaPipe HandLandmarker."""

    GESTURE_MAP = {
        "open_palm":   "STOP",
        "pointing":    "FORWARD",
        "fist":        "BACKWARD",
        "thumb_left":  "LEFT",
        "thumb_right": "RIGHT",
        "thumbs_up":   "NONE",
        "none":        "NONE",
    }

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
            VisionTaskRunningMode,
        )

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=HAND_LANDMARKER_PATH),
            running_mode=VisionTaskRunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.75,
            min_tracking_confidence=0.5,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.current_gesture = "none"
        self._lock = threading.Lock()
        self._frame_ts = 0

    def _classify_gesture(self, landmarks):
        tip_ids = [4, 8, 12, 16, 20]
        pip_ids = [3, 6, 10, 14, 18]

        wrist     = landmarks[0]
        thumb_tip = landmarks[4]
        thumb_pip = landmarks[3]
        thumb_up  = abs(thumb_tip.x - wrist.x) > abs(thumb_pip.x - wrist.x)

        index_up  = landmarks[tip_ids[1]].y < landmarks[pip_ids[1]].y
        middle_up = landmarks[tip_ids[2]].y < landmarks[pip_ids[2]].y
        ring_up   = landmarks[tip_ids[3]].y < landmarks[pip_ids[3]].y
        pinky_up  = landmarks[tip_ids[4]].y < landmarks[pip_ids[4]].y

        if index_up and middle_up and ring_up and pinky_up:
            return "open_palm"
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "pointing"
        if not index_up and not middle_up and not ring_up and not pinky_up and not thumb_up:
            return "fist"
        if thumb_up and not index_up and not middle_up and not ring_up and not pinky_up:
            if thumb_tip.x < wrist.x - 0.12:
                return "thumb_left"
            elif thumb_tip.x > wrist.x + 0.12:
                return "thumb_right"
            return "thumbs_up"
        return "none"

    def _draw_landmarks(self, frame, landmarks, h, w):
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for start, end in HAND_CONNECTIONS:
            cv2.line(frame, pts[start], pts[end], (0, 255, 200), 2)
        for pt in pts:
            cv2.circle(frame, pt, 4, (0, 200, 255), -1)

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._frame_ts += 33
        result   = self.landmarker.detect_for_video(mp_image, self._frame_ts)

        gesture = "none"
        if result.hand_landmarks:
            for hand_lm in result.hand_landmarks:
                gesture = self._classify_gesture(hand_lm)
                self._draw_landmarks(frame, hand_lm, h, w)

        with self._lock:
            self.current_gesture = gesture
        return gesture

    def get_gesture(self):
        with self._lock:
            return self.current_gesture

    def get_command(self):
        return self.GESTURE_MAP.get(self.get_gesture(), "NONE")

    def close(self):
        try:
            self.landmarker.close()
        except Exception:
            pass
