"""Centralized, environment-driven configuration for Echo.

Every deployment-specific value (RPi address, Ollama endpoint, model paths,
thresholds) is read from environment variables with a sane default, so the
same code runs on any machine by editing a local ``.env`` file — no source
edits required. Copy ``.env.example`` to ``.env`` and adjust.

Import the values you need directly, e.g.::

    from echo.config import RPI_BASE_URL, OLLAMA_MODEL
"""

import os

from dotenv import load_dotenv

# Load .env from the project root (if present) before reading any variable.
load_dotenv()


def _get(name: str, default: str) -> str:
    val = os.getenv(name)
    return val if val not in (None, "") else default


def _get_float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except ValueError:
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except ValueError:
        return default


# ---------------------------------------------------------------------------
# Model paths (laptop AI server)
# ---------------------------------------------------------------------------
VISION_MODEL_PATH = _get("VISION_MODEL_PATH", "robot-assistant/models/yolo11n.pt")
WHISPER_BASE_MODEL = _get("WHISPER_BASE_MODEL", "openai/whisper-medium")
HAND_LANDMARKER_PATH = _get("HAND_LANDMARKER_PATH", "robot-assistant/models/hand_landmarker.task")
YOLO_CONF_THRESHOLD = _get_float("YOLO_CONF_THRESHOLD", 0.45)

# ---------------------------------------------------------------------------
# LLM brain (Ollama)
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = _get("OLLAMA_MODEL", "llama3.2:3b")
MAX_HISTORY_TURNS = _get_int("MAX_HISTORY_TURNS", 4)  # sliding window for memory

# ---------------------------------------------------------------------------
# Raspberry Pi robot API
# ---------------------------------------------------------------------------
RPI_IP = _get("RPI_IP", "192.168.137.155")
RPI_PORT = _get("RPI_PORT", "5000")
# RPI_BASE_URL can be overridden wholesale; otherwise it is built from IP + port.
RPI_BASE_URL = _get("RPI_BASE_URL", f"http://{RPI_IP}:{RPI_PORT}")
RPI_HTTP_TIMEOUT = _get_float("RPI_HTTP_TIMEOUT", 1.5)

RPI_VIDEO_STREAM = f"{RPI_BASE_URL}/video_feed"
RPI_AUDIO_STREAM = f"{RPI_BASE_URL}/audio_feed"
RPI_SPEAK_URL = f"{RPI_BASE_URL}/speak"
RPI_MOVE_URL = f"{RPI_BASE_URL}/gerak"
RPI_SERVO_URL = f"{RPI_BASE_URL}/kamera"
RPI_EYES_URL = f"{RPI_BASE_URL}/eyes"

# ---------------------------------------------------------------------------
# Static command mappings (protocol contract with the RPi firmware)
# ---------------------------------------------------------------------------
COMMAND_TO_RPI = {
    "FORWARD": "F", "BACKWARD": "B",
    "LEFT": "L", "RIGHT": "R",
    "STOP": "S", "NONE": None,
}

SERVO_COMMANDS = {"left": "kiri", "center": "tengah", "right": "kanan"}
