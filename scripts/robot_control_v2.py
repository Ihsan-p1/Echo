import cv2
import requests
import torch
import numpy as np
import threading
import queue
import time
import re
import random
import logging
from logging.handlers import RotatingFileHandler
import webrtcvad
import mediapipe as mp
from openwakeword.model import Model as WakeWordModel
from ultralytics import YOLO
from peft import PeftModel
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    WhisperForConditionalGeneration,
    AutoProcessor,
    BitsAndBytesConfig,
)
from colorama import Fore, Style, init

init(autoreset=True)

# --- CONFIGURATION ---
VISION_MODEL_PATH     = "robot-assistant/models/yolo11n.pt"
WHISPER_BASE_MODEL    = "openai/whisper-medium"
WHISPER_ADAPTER_PATH  = "robot-assistant/models/whisper-finetuned-best"
# FIX 1: Use base instruction-tuned model directly — LoRA adapter removed.
# Rationale: 100-step fine-tune on a small dataset degrades instruction-following
# of the base model rather than improving it. The base Llama-3.2-3B-Instruct is
# more reliably aligned with our strict XML prompt format.
LLM_BASE_MODEL        = "unsloth/Llama-3.2-3B-Instruct-bnb-4bit"
HAND_LANDMARKER_PATH  = "robot-assistant/models/hand_landmarker.task"
YOLO_CONF_THRESHOLD   = 0.45

# --- RASPBERRY PI ROBOT API ---
RPI_BASE_URL          = "http://192.168.137.155:5000"
RPI_VIDEO_STREAM      = f"{RPI_BASE_URL}/video_feed"
RPI_AUDIO_STREAM      = f"{RPI_BASE_URL}/audio_feed"
RPI_SPEAK_URL         = f"{RPI_BASE_URL}/speak"
RPI_MOVE_URL          = f"{RPI_BASE_URL}/gerak"
RPI_HTTP_TIMEOUT      = 1.5  # seconds — prevent main loop freeze on network drop

# Mapping from script commands → RPi API command values
COMMAND_TO_RPI = {
    "FORWARD": "F", "BACKWARD": "B",
    "LEFT": "L",    "RIGHT": "R",
    "STOP": "S",    "NONE": None,
}

# --- SERVO (Camera Pan) API ---
RPI_SERVO_URL  = f"{RPI_BASE_URL}/kamera"
RPI_EYES_URL   = f"{RPI_BASE_URL}/eyes"
SERVO_COMMANDS = {"left": "kiri", "center": "tengah", "right": "kanan"}

# Wake word greeting — spoken immediately after "Echo" is detected
WAKE_GREETING = "Hi, Echo here. What kind of help do you need today?"

VALID_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP", "NONE"}

# Explicit movement keywords — used by the safety gate before sending to LLM
# Any voice input that does NOT contain these words should never produce a movement command.
MOVEMENT_TRIGGER_WORDS = {
    "forward", "backward", "back", "left", "right", "turn", "move",
    "go", "stop", "halt", "reverse", "advance", "retreat",
}

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

GESTURE_COMMAND_MAP = {
    "pointing":    "FORWARD",
    "open_palm":   "STOP",
    "fist":        "BACKWARD",
    "thumb_left":  "LEFT",
    "thumb_right": "RIGHT",
}

GESTURE_RESPONSE_MAP = {
    "pointing":    "Moving forward.",
    "open_palm":   "Stopping.",
    "fist":        "Moving backward.",
    "thumb_left":  "Turning left.",
    "thumb_right": "Turning right.",
}


# ---------------------------------------------------------------------------
# GestureDetector
# ---------------------------------------------------------------------------
class GestureDetector:
    """Deterministic gesture → command mapping via MediaPipe HandLandmarker."""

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
        from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
        from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode
        from mediapipe.tasks.python import BaseOptions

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


# ---------------------------------------------------------------------------
# RemoteAudioStream — reads PCM audio from RPi HTTP stream
# ---------------------------------------------------------------------------
class RemoteAudioStream:
    """
    Connects to an HTTP endpoint that streams raw PCM audio (16-bit, 16kHz, mono)
    and buffers it for consumption by wake word detection and VAD recording.

    Design follows ThreadedVideoCapture: a daemon thread reads continuously,
    and consumers call read() to pull audio chunks on demand.
    """

    def __init__(self, url, sample_rate=16000, reconnect_delay=2.0):
        self.url = url
        self.sample_rate = sample_rate
        self.reconnect_delay = reconnect_delay
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._running = True
        self._connected = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        # Wait for initial connection (up to 10s, matching video pattern)
        if not self._connected.wait(timeout=10):
            print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                  f"Warning: no audio connection in 10s — retrying in background")

    def _reader(self):
        """Background thread: continuously reads audio bytes from RPi HTTP stream."""
        while self._running:
            try:
                print(f"{Fore.YELLOW}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connecting to {self.url}...")
                resp = requests.get(self.url, stream=True, timeout=10)
                resp.raise_for_status()
                self._connected.set()
                print(f"{Fore.GREEN}[AUDIO STREAM]{Style.RESET_ALL} Connected.")

                # chunk_size=2560 = 1280 samples * 2 bytes = 80ms of audio
                for chunk in resp.iter_content(chunk_size=2560):
                    if not self._running:
                        break
                    if chunk:
                        with self._lock:
                            self._buffer.extend(chunk)
                            # Cap buffer at 5 seconds to prevent unbounded growth
                            max_bytes = self.sample_rate * 2 * 5
                            if len(self._buffer) > max_bytes:
                                self._buffer = self._buffer[-max_bytes:]

            except requests.exceptions.ConnectionError:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connection lost — retrying in {self.reconnect_delay}s")
            except requests.exceptions.Timeout:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connection timeout — retrying in {self.reconnect_delay}s")
            except Exception as e:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Stream error: {e} — retrying in {self.reconnect_delay}s")

            if self._running:
                time.sleep(self.reconnect_delay)

    def read(self, num_samples):
        """
        Read exactly num_samples int16 samples from the buffer.
        Blocks until enough data is available or stream is stopped.
        Returns np.ndarray of dtype int16, or empty array if stopped.
        """
        num_bytes = num_samples * 2  # int16 = 2 bytes per sample
        while self._running:
            with self._lock:
                if len(self._buffer) >= num_bytes:
                    data = bytes(self._buffer[:num_bytes])
                    del self._buffer[:num_bytes]
                    return np.frombuffer(data, dtype=np.int16)
            time.sleep(0.005)  # 5ms poll
        return np.array([], dtype=np.int16)

    def flush(self):
        """Discard all buffered audio (call when switching from wake word to VAD)."""
        with self._lock:
            self._buffer.clear()

    def is_connected(self):
        return self._connected.is_set()

    def stop(self):
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=3)


# ---------------------------------------------------------------------------
# WakeWordListener
# ---------------------------------------------------------------------------
class WakeWordListener:
    def __init__(self, audio_stream, sensitivity=0.3, debug=True):
        self.audio_stream = audio_stream
        self.oww = WakeWordModel(
            wakeword_models=["alexa"],
            inference_framework="onnx"
        )
        self.sensitivity  = sensitivity
        self.debug        = debug
        self._activated   = threading.Event()
        self._running     = False
        self._paused      = threading.Event()  # when SET, listener is paused
        self._thread      = None

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def pause(self):
        """Pause detection (e.g. while robot is speaking/listening)."""
        self._paused.set()
        self.oww.reset()  # clear any partial activations

    def resume(self):
        """Resume detection."""
        self.oww.reset()  # clear any buffered audio from paused period
        self._paused.clear()

    def _listen_loop(self):
        try:
            print(f"{Fore.YELLOW}[WAKE]{Style.RESET_ALL} Waiting for remote audio stream...")
            if not self.audio_stream.is_connected():
                self.audio_stream._connected.wait(timeout=30)
            print(f"{Fore.GREEN}[WAKE]{Style.RESET_ALL} Listener active — say 'Echo' to activate.")

            while self._running:
                try:
                    chunk = self.audio_stream.read(1280)
                    if chunk.size == 0:
                        break  # stream stopped
                    # Skip prediction while paused (robot is speaking/listening)
                    if self._paused.is_set():
                        continue
                    preds = self.oww.predict(chunk)
                    for model_name, score in preds.items():
                        # Debug: show near-miss scores so user can calibrate
                        if self.debug and score > 0.1:
                            print(f"  [WAKE DEBUG] Echo: {score:.3f}"
                                  f" (threshold: {self.sensitivity})")
                        if score > self.sensitivity:
                            print(f"\n{Fore.GREEN}{Style.BRIGHT}[WAKE]{Style.RESET_ALL} "
                                  f"Echo detected! (score: {score:.2f})")
                            self._activated.set()
                            self.oww.reset()
                            time.sleep(0.3)
                except Exception as e:
                    print(f"{Fore.RED}[WAKE ERROR]{Style.RESET_ALL} Error reading audio: {e}")
                    time.sleep(1)
        except Exception as e:
            print(f"{Fore.RED}[WAKE ERROR]{Style.RESET_ALL} Could not start wake word listener: {e}")
        finally:
            print(f"{Fore.YELLOW}[WAKE]{Style.RESET_ALL} Listener thread stopped.")

    def check_activated(self):
        if self._activated.is_set():
            self._activated.clear()
            return True
        return False


# ---------------------------------------------------------------------------
# ThreadedVideoCapture — always returns the LATEST frame (no buffer delay)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# EchoRobot
# ---------------------------------------------------------------------------
class EchoRobot:
    def __init__(self):
        print("Initializing Echo Robot Systems...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # FIX 2: Thread-safe context access.
        # visual_context is written by the main thread (YOLO) and read by the
        # audio worker thread (LLM). Without a lock, reads can observe a partial
        # list reassignment under CPython's GIL semantics.
        self._context_lock  = threading.Lock()
        self._visual_context = []  # always access via the property below

        # 1. Vision
        print("Loading Vision Module (YOLO)...")
        self.vision_model = YOLO(VISION_MODEL_PATH)

        # 2. STT — Whisper-medium on CPU (same accuracy, frees VRAM for LLM)
        print("Loading Audio Module (Whisper-medium on CPU)...")
        self.stt_device = "cpu"
        self.stt_model = WhisperForConditionalGeneration.from_pretrained(
            WHISPER_BASE_MODEL,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        )  # stays on CPU
        self.stt_processor = AutoProcessor.from_pretrained(WHISPER_BASE_MODEL)

        # 3. LLM — 3B model on GPU for conversation + commands
        print("Loading Brain Module (Llama 3.2 3B on GPU)...")
        self.llm_model = AutoModelForCausalLM.from_pretrained(
            LLM_BASE_MODEL,
            device_map="auto",
        )
        self.llm_model.eval()
        self.llm_tokenizer = AutoTokenizer.from_pretrained(LLM_BASE_MODEL)
        self.llm_tokenizer.pad_token = self.llm_tokenizer.eos_token

        # 4. Gesture
        print("Loading Gesture Module (MediaPipe)...")
        self.gesture_detector = GestureDetector()

        # 5. Remote audio stream (from RPi USB webcam mic)
        print("Connecting to Remote Audio Stream (RPi mic)...")
        self.audio_stream = RemoteAudioStream(RPI_AUDIO_STREAM)

        # 6. Wake word (uses remote audio stream)
        print("Loading Wake Word Module (openwakeword)...")
        self.wakeword = WakeWordListener(
            audio_stream=self.audio_stream,
            sensitivity=0.4,
            debug=True
        )

        # 7. Threading
        self.audio_trigger  = queue.Queue()
        self.response_queue = queue.Queue()
        self.robot_state    = "IDLE"
        self._palm_greeted   = False   # greeting triggered by open palm
        self._palm_lost_time = None    # timestamp when palm was last lost
        self._greet_cooldown = 0.0     # time.time() when greeting cooldown expires
        self._PALM_LOST_GRACE  = 3.0   # seconds before resetting (anti-flicker)
        self._GREET_COOLDOWN_S = 10.0  # seconds between auto-greetings
        self._last_servo_cmd   = ""    # last servo direction sent
        self._last_servo_time  = 0.0   # debounce servo commands
        self._person_cx        = None  # person center-x pixel for servo tracking
        self._patrol_interrupt  = False # flag to cancel patrol mid-sequence

        # 8. Rotating logger
        log_handler = RotatingFileHandler(
            'robot_history.log', maxBytes=5 * 1024 * 1024, backupCount=3)
        logging.basicConfig(handlers=[log_handler], level=logging.INFO,
                            format='%(asctime)s | %(message)s')
        self.logger = logging.getLogger('echo')

        # VRAM report
        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1024 ** 3
            total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            pct   = alloc / total * 100
            color = Fore.RED if pct > 90 else Fore.YELLOW if pct > 75 else Fore.GREEN
            print(f"{color}[VRAM] {alloc:.2f}GB / {total:.2f}GB ({pct:.0f}% used){Style.RESET_ALL}")
            if pct > 90:
                print(f"{Fore.RED}{Style.BRIGHT}[VRAM WARNING] >90% — high OOM risk!{Style.RESET_ALL}")

        print(f"{Fore.GREEN}{Style.BRIGHT}Robot Systems Online!{Style.RESET_ALL}")
        print(f"  Say {Fore.CYAN}'Hey Echo'{Style.RESET_ALL} or press {Fore.CYAN}'s'{Style.RESET_ALL} to speak")
        print(f"  Press {Fore.YELLOW}'g'{Style.RESET_ALL} for gesture, {Fore.RED}'q'{Style.RESET_ALL} to quit")

    # ------------------------------------------------------------------
    # Thread-safe visual_context property
    # ------------------------------------------------------------------
    @property
    def visual_context(self):
        with self._context_lock:
            return list(self._visual_context)  # return a shallow copy

    @visual_context.setter
    def visual_context(self, value):
        with self._context_lock:
            self._visual_context = value

    # ------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------
    def get_visual_context(self, frame):
        h, w    = frame.shape[:2]
        results = self.vision_model(frame, conf=YOLO_CONF_THRESHOLD, verbose=False)
        items   = []
        self._person_cx = None  # reset each frame

        for r in results:
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
                name = self.vision_model.names[int(cls)]
                x1, y1, x2, y2 = box.tolist()
                cx = (x1 + x2) / 2

                # Store person center-x for servo tracking
                if name == "person" and self._person_cx is None:
                    self._person_cx = cx

                h_pos = "left" if cx < w * 0.33 else ("center" if cx < w * 0.66 else "right")

                area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)
                dist = "close" if area_ratio > 0.3 else ("nearby" if area_ratio > 0.1 else "far")

                color_map = {"close": (0, 0, 255), "nearby": (0, 255, 255), "far": (0, 255, 0)}
                color = color_map[dist]
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = f"{name} {conf:.0%}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (int(x1), int(y1) - lh - 6),
                              (int(x1) + lw, int(y1)), color, -1)
                cv2.putText(frame, label, (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                items.append(f"{name} ({h_pos}, {dist}, conf:{conf:.2f})")

        return items

    # ------------------------------------------------------------------
    # Audio — VAD recording
    # ------------------------------------------------------------------
    def record_with_vad(self, sample_rate=16000, silence_threshold=2.5, max_duration=8):
        vad            = webrtcvad.Vad(3)  # aggressiveness 3 = strongly reject noise
        chunk_duration = 0.03
        chunk_size     = int(sample_rate * chunk_duration)
        frames         = []
        speech_frames  = 0   # count actual speech frames (not silence)
        silence_chunks = 0
        max_silence    = int(silence_threshold / chunk_duration)
        max_chunks     = int(max_duration / chunk_duration)
        speaking       = False
        min_speech     = int(0.5 / chunk_duration)  # require at least 0.5s of speech

        print(f"\n{Fore.CYAN}[LISTENING]{Style.RESET_ALL} Speak now... "
              f"(auto-stops after {silence_threshold}s silence, max {max_duration}s)")

        # Tell RPi to show listening eyes
        self.send_eye_state("listening")

        # Flush stale buffered audio so VAD starts with fresh input
        self.audio_stream.flush()

        try:
            while len(frames) < max_chunks:
                chunk = self.audio_stream.read(chunk_size)
                if chunk.size == 0:
                    break  # stream stopped

                chunk_bytes = chunk.tobytes()
                is_speech   = vad.is_speech(chunk_bytes, sample_rate)

                if is_speech:
                    speaking       = True
                    silence_chunks = 0
                    speech_frames += 1
                    frames.append(chunk)
                elif speaking:
                    silence_chunks += 1
                    frames.append(chunk)
                    if silence_chunks > max_silence:
                        print(f"{Fore.GREEN}[VAD]{Style.RESET_ALL} "
                              f"Speech ended ({len(frames) * chunk_duration:.1f}s captured)")
                        break
        except Exception as e:
            print(f"{Fore.RED}[VAD ERROR]{Style.RESET_ALL} Recording failed: {e}")
            return np.array([], dtype=np.float32)

        # Reject if too little actual speech (noise spikes)
        if speech_frames < min_speech:
            print(f"{Fore.YELLOW}[VAD]{Style.RESET_ALL} Too short "
                  f"({speech_frames * chunk_duration:.1f}s speech) — ignoring noise.")
            return np.array([], dtype=np.float32)

        if not frames:
            print(f"{Fore.YELLOW}[VAD]{Style.RESET_ALL} No speech detected.")
            return np.array([], dtype=np.float32)

        audio  = np.concatenate(frames).flatten().astype(np.float32)
        audio /= 32768.0
        return audio

    # ------------------------------------------------------------------
    # LLM — safety gate + inference
    # ------------------------------------------------------------------
    def _contains_movement_intent(self, transcript: str) -> bool:
        """
        Pre-LLM safety gate: returns True only if the transcript contains an
        explicit movement keyword. This prevents ambiguous inputs (e.g. 'move
        to court', 'go away from here') from being sent to the LLM with the
        expectation of a movement command.

        If False, the LLM prompt is still used, but parse_llm_output() will
        enforce NONE as the command — this gate is an additional audit layer.
        """
        words = set(re.findall(r'\b\w+\b', transcript.lower()))
        return bool(words & MOVEMENT_TRIGGER_WORDS)

    def query_brain(self, visual_context, user_input):
        try:
            print("[BRAIN] Analyzing visual context and query...")

            has_movement_intent = self._contains_movement_intent(user_input)
            movement_note = (
                "The user input contains explicit movement keywords. A movement command MAY be appropriate."
                if has_movement_intent else
                "The user input contains NO movement keywords. The <command> MUST be NONE."
            )

            # Format visual context as an explicit numbered list with count.
            # Giving the model the count directly prevents it from miscounting,
            # and the strict "only these objects" instruction reduces hallucination.
            if visual_context:
                obj_lines = "\n".join(f"  {i+1}. {obj}" for i, obj in enumerate(visual_context))
                context_block = (
                    f"Detected objects ({len(visual_context)} total):\n{obj_lines}\n\n"
                    f"STRICT RULE: Your response MUST only reference the {len(visual_context)} "
                    f"object(s) listed above. Never mention any object not in this list."
                )
            else:
                context_block = (
                    "Detected objects: none\n\n"
                    "STRICT RULE: You cannot see anything. Tell the user there are no objects visible."
                )

            # Use ChatML format — correct for Llama-3.2-3B-Instruct (unsloth variant).
            # The previous Alpaca ### Instruction / ### Response format caused the model
            # to reproduce prompt template text verbatim as its output.
            system_prompt = (
                "You are Echo, a robot assistant with a camera and motor control. "
                "You MUST reply using ONLY this exact XML format — no text outside the tags:\n\n"
                "<response>A natural, complete spoken sentence based only on detected objects.</response>\n"
                "<command>FORWARD|BACKWARD|LEFT|RIGHT|STOP|NONE</command>\n\n"
                "COMMAND RULES:\n"
                "- FORWARD  : 'move forward', 'go forward', 'advance'\n"
                "- BACKWARD : 'go back', 'reverse', 'retreat'\n"
                "- LEFT     : 'turn left', 'go left'\n"
                "- RIGHT    : 'turn right', 'go right'\n"
                "- STOP     : 'stop', 'halt'\n"
                "- NONE     : questions, greetings, descriptions, anything ambiguous\n\n"
                f"MOVEMENT GUIDANCE: {movement_note}"
            )

            user_message = (
                f"{context_block}\n\n"
                f"User said: {user_input}\n\n"
                "Reply in the required XML format."
            )

            # Apply the model's built-in chat template so special tokens are
            # handled correctly (e.g. <|im_start|>, <|im_end|>, <|eot_id|>).
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ]
            prompt = self.llm_tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

            inputs = self.llm_tokenizer(prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=120,
                    max_length=None,       # suppress the max_length config warning
                    do_sample=True,
                    temperature=0.1,       # lower = more deterministic, less hallucination
                    top_p=0.9,
                    pad_token_id=self.llm_tokenizer.eos_token_id,
                    eos_token_id=self.llm_tokenizer.eos_token_id,
                )

            # Decode only the newly generated tokens (strip the prompt).
            input_len     = inputs["input_ids"].shape[1]
            new_tokens    = outputs[0][input_len:]
            return self.llm_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"\n{Fore.RED}{Style.BRIGHT}[OOM]{Style.RESET_ALL} VRAM full — cleared cache")
            self.speak_async("Memory is full, please try again.")
            return None
        except Exception as e:
            print(f"\n{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} LLM inference failed: {e}")
            self.speak_async("Sorry, I could not process that.")
            return None

    # ------------------------------------------------------------------
    # FIX 3: Stricter parse_llm_output — NONE is the safe default
    # ------------------------------------------------------------------
    def parse_llm_output(self, raw_output: str, transcript: str = ""):
        """
        Parse XML tags from LLM output.

        Safety contract (two layers):
        1. Structural: if <command> tag is missing, malformed, or unrecognised → NONE.
        2. Semantic:   if the original transcript contains no movement keyword,
                       hard-override any movement command to NONE — regardless of
                       what the LLM decided. This prevents spatial context leakage
                       where the LLM maps positional words (left/right in visual
                       context) onto the command field for non-movement queries.

        The second layer is the critical addition: it makes the safety guarantee
        independent of LLM compliance, which cannot be relied upon at 3B scale.
        """
        def extract_tag(text, tag):
            match = re.search(f'<{tag}>(.*?)</{tag}>', text, re.DOTALL | re.IGNORECASE)
            return match.group(1).strip() if match else None

        response_text = extract_tag(raw_output, "response") or raw_output
        raw_command   = extract_tag(raw_output, "command") or ""

        # Layer 1 — validate command is a known value
        command = raw_command.strip().upper()
        if command not in VALID_COMMANDS:
            if command:
                print(f"{Fore.YELLOW}[PARSE WARN]{Style.RESET_ALL} "
                      f"Unexpected command '{command}' → defaulting to NONE")
            command = "NONE"

        # Layer 2 — hard override: non-movement input MUST produce NONE command.
        # The LLM prompt hint alone is insufficient because small models leak
        # spatial vocabulary from visual context (e.g. "left" in context → LEFT).
        if command != "NONE" and not self._contains_movement_intent(transcript):
            print(f"{Fore.YELLOW}[SAFETY GATE]{Style.RESET_ALL} "
                  f"Command '{command}' blocked — no movement keyword in transcript.")
            command = "NONE"

        # Layer 3 — direct keyword override: if user clearly said a movement
        # command but the 3B LLM hallucinated a wrong one, fix it.
        # This is the final arbiter — user's words always win.
        if self._contains_movement_intent(transcript):
            direct_cmd = self._extract_direct_command(transcript)
            if direct_cmd and direct_cmd != command:
                print(f"{Fore.YELLOW}[CMD OVERRIDE]{Style.RESET_ALL} "
                      f"LLM said '{command}' but user clearly said '{direct_cmd}' → overriding")
                command = direct_cmd

        intent = "COMMAND" if command != "NONE" else "QUERY"
        return intent, response_text, command

    def _contains_movement_intent(self, transcript: str) -> bool:
        """Check if transcript contains any movement-related keywords."""
        text_lower = transcript.lower()
        return any(word in text_lower for word in MOVEMENT_TRIGGER_WORDS)

    def _extract_direct_command(self, transcript: str):
        """
        Directly extract movement command from user's words.
        This bypasses the LLM entirely — user's words are the final arbiter.
        Returns the command string or None if no clear match.
        """
        t = transcript.lower()
        # Order matters: check most specific phrases first
        if "move forward" in t or "go forward" in t or "advance" in t:
            return "FORWARD"
        if "move back" in t or "go back" in t or "reverse" in t or "retreat" in t:
            return "BACKWARD"
        if "turn left" in t or "go left" in t:
            return "LEFT"
        if "turn right" in t or "go right" in t:
            return "RIGHT"
        if "stop" in t or "halt" in t:
            return "STOP"
        # Single-word fallbacks (less specific)
        if "forward" in t:
            return "FORWARD"
        if "backward" in t or "back" in t:
            return "BACKWARD"
        if "left" in t:
            return "LEFT"
        if "right" in t:
            return "RIGHT"
        return None

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------
    def _clean_speech_text(self, text):
        match = re.search(r'<response>(.*?)</response>', text, re.DOTALL)
        if match:
            return match.group(1).strip()

        text = re.sub(r'<command>.*?</command>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', '', text)

        lines = []
        for line in text.split('\n'):
            s = line.strip()
            if not s or s.startswith('###'):
                continue
            if re.match(r'^(Motor Command|Command|Intent)\s*:', s, re.I):
                continue
            if re.match(r'^(FORWARD|BACKWARD|LEFT|RIGHT|STOP|NONE|QUERY|COMMAND|GESTURE_COMMAND)$',
                        s, re.I):
                continue
            lines.append(s)

        result = re.sub(r'\s+', ' ', ' '.join(lines)).strip()
        return "" if re.match(r'^\d+$', result) else result

    def _play_greeting(self):
        """Play the wake word greeting via RPi Bluetooth speaker (blocks until done)."""
        try:
            # Use clean text for consistency
            clean_text = self._clean_speech_text(WAKE_GREETING)
            print(f"{Fore.CYAN}{Style.BRIGHT}[ECHO]{Style.RESET_ALL} {clean_text}")
            
            # Small delay to ensure RPi audio subsystem is ready
            time.sleep(0.1)
            
            resp = requests.post(RPI_SPEAK_URL, json={"text": clean_text}, timeout=30)
            if resp.status_code != 200:
                print(f"{Fore.RED}[TTS ERROR] Greeting returned status {resp.status_code}{Style.RESET_ALL}")
                
        except Exception as e:
            print(f"[TTS ERROR] Greeting failed: {e}")

    def speak_async(self, text):
        clean_text = self._clean_speech_text(text)
        if not clean_text:
            return

        def _speak():
            try:
                self.wakeword.pause()  # prevent self-triggering
                print(f"{Fore.BLUE}{Style.BRIGHT}[🔊 SPEAKING]{Style.RESET_ALL} {clean_text}")
                resp = requests.post(RPI_SPEAK_URL, json={"text": clean_text}, timeout=30)
                if resp.status_code != 200:
                    print(f"{Fore.RED}[TTS ERROR]{Style.RESET_ALL} "
                          f"RPi returned {resp.status_code}: {resp.text}")
            except requests.exceptions.ConnectionError:
                print(f"{Fore.RED}[TTS ERROR]{Style.RESET_ALL} "
                      f"Cannot connect to RPi TTS at {RPI_SPEAK_URL}")
            except requests.exceptions.Timeout:
                print(f"{Fore.RED}[TTS ERROR]{Style.RESET_ALL} "
                      f"RPi TTS timed out (>30s)")
            except Exception as e:
                print(f"[TTS ERROR] Speech failed: {e}")
            finally:
                time.sleep(0.5)  # brief pause after RPi finishes playing
                self.wakeword.resume()

        threading.Thread(target=_speak, daemon=True).start()

    # ------------------------------------------------------------------
    # Gesture — deterministic, bypasses LLM entirely
    # ------------------------------------------------------------------
    def handle_gesture_command(self, gesture):
        command  = GESTURE_COMMAND_MAP.get(gesture)
        response = GESTURE_RESPONSE_MAP.get(gesture, "Gesture not recognized.")
        if command:
            self.send_motor_command(command)
            self.speak_async(response)
            print(f"\n{Fore.YELLOW}{'='*50}")
            print(f"{Fore.YELLOW}{Style.BRIGHT}[GESTURE]{Style.RESET_ALL} "
                  f"{gesture} → {Fore.RED}{command}")
            print(f"{Fore.YELLOW}{'='*50}\n")
            self.logger.info(
                f"Intent: GESTURE_COMMAND | Source: gesture | "
                f"Context: {self.visual_context} | Input: gesture:{gesture} | "
                f"Response: {response} | Command: {command}")
        else:
            print(f"{Fore.YELLOW}[GESTURE]{Style.RESET_ALL} '{gesture}' — no mapping found.")

    def send_motor_command(self, command):
        """Send movement command to RPi robot via HTTP (non-blocking)."""
        rpi_cmd = COMMAND_TO_RPI.get(command)
        if rpi_cmd is None:
            return

        def _send():
            try:
                url = f"{RPI_MOVE_URL}/{rpi_cmd}"
                resp = requests.get(url, timeout=RPI_HTTP_TIMEOUT)
                print(f"{Fore.MAGENTA}[MOTOR]{Style.RESET_ALL} >> {command} "
                      f"({rpi_cmd}) → HTTP {resp.status_code}")
            except requests.exceptions.Timeout:
                print(f"{Fore.RED}[MOTOR TIMEOUT]{Style.RESET_ALL} "
                      f"RPi unreachable for '{command}'")
            except requests.exceptions.ConnectionError:
                print(f"{Fore.RED}[MOTOR ERROR]{Style.RESET_ALL} "
                      f"Cannot connect to RPi at {RPI_BASE_URL}")
            except Exception as e:
                print(f"{Fore.RED}[MOTOR ERROR]{Style.RESET_ALL} {e}")

        threading.Thread(target=_send, daemon=True).start()

    def send_servo_command(self, direction):
        """Send servo pan command to RPi (non-blocking). direction: left/center/right"""
        servo_cmd = SERVO_COMMANDS.get(direction)
        if servo_cmd is None:
            return

        def _send():
            try:
                url = f"{RPI_SERVO_URL}/{servo_cmd}"
                resp = requests.get(url, timeout=RPI_HTTP_TIMEOUT)
                print(f"{Fore.CYAN}[SERVO]{Style.RESET_ALL} >> {direction} "
                      f"({servo_cmd}) \u2192 HTTP {resp.status_code}")
            except requests.exceptions.Timeout:
                print(f"{Fore.RED}[SERVO TIMEOUT]{Style.RESET_ALL} "
                      f"RPi unreachable for servo '{direction}'")
            except requests.exceptions.ConnectionError:
                print(f"{Fore.RED}[SERVO ERROR]{Style.RESET_ALL} "
                      f"Cannot connect to RPi at {RPI_BASE_URL}")
            except Exception as e:
                print(f"{Fore.RED}[SERVO ERROR]{Style.RESET_ALL} {e}")

        threading.Thread(target=_send, daemon=True).start()

    def send_eye_state(self, state):
        """Set RPi LCD eye state: idle, speaking, listening, sleep."""
        def _send():
            try:
                url = f"{RPI_EYES_URL}/{state}"
                requests.get(url, timeout=RPI_HTTP_TIMEOUT)
            except Exception:
                pass  # non-critical, don't spam logs
        threading.Thread(target=_send, daemon=True).start()
    # Audio pipeline worker thread
    # ------------------------------------------------------------------
    def _audio_pipeline_worker(self):
        while True:
            trigger_source = self.audio_trigger.get()
            if trigger_source is None:
                break

            try:
                self.robot_state = "LISTENING"
                self.wakeword.pause()  # pause wake word during recording

                # Play greeting if triggered by wake word
                if trigger_source == "wake_word":
                    self._play_greeting()
                    time.sleep(3.0)  # wait for BT speaker to finish
                    self.audio_stream.flush()  # discard greeting echo from mic

                # Wait for speaker audio to fully dissipate before recording
                if trigger_source == "auto_detect":
                    time.sleep(1.0)
                    self.audio_stream.flush()

                audio_data = self.record_with_vad()

                if audio_data.size == 0:
                    self.robot_state = "IDLE"
                    self.audio_stream.flush()
                    time.sleep(1.0)  # cooldown before wake word resumes
                    self.wakeword.resume()
                    continue

                self.robot_state = "THINKING"
                print("[AUDIO CAPTURED] Transcribing...")

                input_features = self.stt_processor(
                    audio_data, sampling_rate=16000, return_tensors="pt"
                ).input_features.to(self.stt_device).to(torch.float32)

                predicted_ids = self.stt_model.generate(
                    input_features,
                    attention_mask=torch.ones(input_features.shape[:2],
                                             dtype=torch.long, device=self.stt_device),
                    language="en",
                    task="transcribe",
                    suppress_tokens=[],
                    forced_decoder_ids=None,
                )
                transcript = self.stt_processor.batch_decode(
                    predicted_ids, skip_special_tokens=True
                )[0].strip()

                if not transcript:
                    self.robot_state = "IDLE"
                    self.audio_stream.flush()
                    time.sleep(1.0)
                    self.wakeword.resume()
                    continue

                # Filter out Whisper hallucination artifacts
                # Detect [Music], [faint buzzing], (blank audio), (bell dings), etc.
                if re.search(r'[\[\(].*[\]\)]', transcript):
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} Whisper artifact detected: '{transcript}', ignoring.")
                    self.robot_state = "IDLE"
                    self.audio_stream.flush()
                    time.sleep(3.0)  # long cooldown to avoid re-triggering wake word
                    self.wakeword.resume()
                    continue

                cleaned = re.sub(r'[_.]', ' ', transcript).strip().lower()
                blank_patterns = {"blank audio", "silence", "you", "thank you",
                                  "thanks for watching", "music", "applause",
                                  "faint buzzing", "buzzing", "humming", ""}
                if cleaned in blank_patterns or len(cleaned) <= 2:
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} Blank/noise detected, ignoring.")
                    self.robot_state = "IDLE"
                    self.wakeword.resume()
                    continue

                print(f"\n{Fore.CYAN}{Style.BRIGHT}USER ({trigger_source}):{Style.RESET_ALL} {transcript}")

                current_gesture = self.gesture_detector.get_gesture()
                user_input      = f"voice: {transcript}"
                if current_gesture != "none":
                    user_input += f" | gesture: {current_gesture}"

                # FIX 2: Read visual_context via the thread-safe property (returns a copy).
                context_snapshot = self.visual_context

                raw_output = self.query_brain(context_snapshot, user_input)
                if raw_output is None:
                    self.robot_state = "IDLE"
                    self.wakeword.resume()
                    continue

                intent, resp_text, cmd_text = self.parse_llm_output(raw_output, transcript)
                self.response_queue.put((intent, resp_text, cmd_text, user_input, trigger_source))

            except Exception as e:
                print(f"{Fore.RED}[PIPELINE ERROR]{Style.RESET_ALL} {e}")
                self.robot_state = "IDLE"
                self.wakeword.resume()  # ensure listener resumes on error

    # ------------------------------------------------------------------
    # Sentinel patrol — periodic scanning when IDLE
    # ------------------------------------------------------------------
    def _sentinel_worker(self):
        """Background thread: patrols area every 20-30s when robot is IDLE."""
        while True:
            # Wait 10 seconds before next patrol check
            time.sleep(10)

            # Only patrol if IDLE and no person detected
            if self.robot_state != "IDLE" or self._person_cx is not None:
                continue

            self._patrol_interrupt = False
            self.robot_state = "PATROLLING"
            print(f"\n{Fore.CYAN}{Style.BRIGHT}[SENTINEL]{Style.RESET_ALL} "
                  f"Starting patrol scan...")

            try:
                # --- Phase 1: Servo scan (camera head) ---
                for direction in ["left", "center", "right", "center"]:
                    if self._patrol_interrupt:
                        break
                    self.send_servo_command(direction)
                    time.sleep(2.0)

                # --- Phase 2: Body turn (tank tracks) ---
                if not self._patrol_interrupt:
                    # Turn left ~30deg (1s)
                    self.send_motor_command("LEFT")
                    time.sleep(1.0)
                    self.send_motor_command("STOP")
                    time.sleep(2.0)

                if not self._patrol_interrupt:
                    # Turn right ~60deg (2s) — passes center, ends right
                    self.send_motor_command("RIGHT")
                    time.sleep(2.0)
                    self.send_motor_command("STOP")
                    time.sleep(2.0)

                if not self._patrol_interrupt:
                    # Return to center ~30deg left (1s)
                    self.send_motor_command("LEFT")
                    time.sleep(1.0)
                    self.send_motor_command("STOP")

                # Reset servo to center
                self.send_servo_command("center")
                print(f"{Fore.CYAN}[SENTINEL]{Style.RESET_ALL} Patrol complete.")

            except Exception as e:
                print(f"{Fore.RED}[SENTINEL ERROR]{Style.RESET_ALL} {e}")
                self.send_motor_command("STOP")
            finally:
                if self.robot_state == "PATROLLING":
                    self.robot_state = "IDLE"

    def _interrupt_patrol(self):
        """Interrupt patrol immediately — called when person detected."""
        if self.robot_state == "PATROLLING":
            self._patrol_interrupt = True
            self.send_motor_command("STOP")
            self.send_servo_command("center")
            self.robot_state = "IDLE"
            print(f"{Fore.YELLOW}[SENTINEL]{Style.RESET_ALL} "
                  f"Patrol interrupted — activity detected!")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        print(f"{Fore.CYAN}[VIDEO]{Style.RESET_ALL} Connecting to RPi stream: {RPI_VIDEO_STREAM}")
        cap = ThreadedVideoCapture(RPI_VIDEO_STREAM)
        self.wakeword.start()
        audio_worker = threading.Thread(target=self._audio_pipeline_worker, daemon=True)
        audio_worker.start()
        sentinel_worker = threading.Thread(target=self._sentinel_worker, daemon=True)
        sentinel_worker.start()
        print(f"{Fore.CYAN}[SENTINEL]{Style.RESET_ALL} Patrol mode active (every 20-30s)")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue  # skip frame, don't quit — stream may reconnect

            # FIX 2: Write via the thread-safe setter.
            self.visual_context = self.get_visual_context(frame)

            gesture = self.gesture_detector.process_frame(frame)

            # --- Open palm greeting (debounced) ---
            if self.robot_state == "IDLE":
                now = time.time()
                if gesture == "open_palm":
                    self._palm_lost_time = None
                    if not self._palm_greeted and now > self._greet_cooldown:
                        self.send_motor_command("STOP")
                        self.speak_async("Hello! I see you. How can I help?")
                        self._palm_greeted = True
                        self._greet_cooldown = now + self._GREET_COOLDOWN_S
                        self.robot_state = "SPEAKING"
                        # Auto-open mic after greeting finishes (~7s delay for BT speaker)
                        def _auto_listen():
                            self.audio_stream.flush()  # discard any robot speech captured by mic
                            self._set_idle()
                            self.audio_trigger.put("auto_detect")
                        threading.Timer(7.0, _auto_listen).start()
                else:
                    if self._palm_greeted:
                        if self._palm_lost_time is None:
                            self._palm_lost_time = now
                        elif now - self._palm_lost_time > self._PALM_LOST_GRACE:
                            self._palm_greeted = False
                            self._palm_lost_time = None

            # --- Interrupt patrol if person or hand detected ---
            if self.robot_state == "PATROLLING":
                if self._person_cx is not None or gesture != "none":
                    self._interrupt_patrol()

            # --- Servo tracking: follow person with wide dead zone ---
            if self.robot_state == "IDLE":
                now = time.time()
                # Use stored person center-x from get_visual_context
                if self._person_cx is not None:
                    # Interrupt patrol if person detected
                    self._interrupt_patrol()
                    frame_w = frame.shape[1] if frame is not None else 640
                    ratio = self._person_cx / frame_w
                    # Wide dead zone: only move servo when person is far off center
                    if ratio < 0.20:
                        target_dir = "left"
                    elif ratio > 0.80:
                        target_dir = "right"
                    else:
                        target_dir = "center"
                    # Debounce: 2s between commands, skip if same direction
                    if (target_dir != self._last_servo_cmd
                            and now - self._last_servo_time > 2.0):
                        self.send_servo_command(target_dir)
                        self._last_servo_cmd = target_dir
                        self._last_servo_time = now

            if self.wakeword.check_activated() and self.robot_state == "IDLE":
                self.audio_trigger.put("wake_word")

            try:
                intent, resp_text, cmd_text, user_input, source = self.response_queue.get_nowait()

                intent_colors = {"QUERY": Fore.CYAN, "COMMAND": Fore.MAGENTA,
                                 "GESTURE_COMMAND": Fore.YELLOW}
                intent_color  = intent_colors.get(intent, Fore.WHITE)

                print(f"\n{Fore.YELLOW}{'='*50}")
                print(f"{intent_color}{Style.BRIGHT}[{intent}]{Style.RESET_ALL} via {source}")
                print(f"{Fore.GREEN}{Style.BRIGHT}RESPONSE:{Style.RESET_ALL} {resp_text}")
                print(f"{Fore.MAGENTA}{Style.BRIGHT}COMMAND:{Style.RESET_ALL} {Fore.RED}{cmd_text}")
                print(f"{Fore.YELLOW}{'='*50}\n")

                self.robot_state = "SPEAKING"
                if resp_text and resp_text != "N/A":
                    self.speak_async(resp_text)

                # Only execute movement commands — log everything
                if cmd_text != "NONE":
                    self.send_motor_command(cmd_text)

                self.logger.info(
                    f"Intent: {intent} | Source: {source} | "
                    f"Context: {self.visual_context} | "
                    f"Input: {user_input} | Response: {resp_text} | Command: {cmd_text}")

                threading.Timer(1.0, self._set_idle).start()

            except queue.Empty:
                pass

            # HUD
            state_colors = {
                "IDLE": (128, 128, 128), "LISTENING": (0, 255, 255),
                "THINKING": (255, 165, 0), "SPEAKING": (0, 200, 255),
            }
            state_color = state_colors.get(self.robot_state, (255, 255, 255))
            ctx_snapshot = self.visual_context  # one lock acquisition for display
            cv2.putText(frame, f"Context: {', '.join(ctx_snapshot)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            gesture_color = (0, 255, 255) if gesture != "none" else (128, 128, 128)
            cv2.putText(frame, f"Gesture: {gesture}", (10, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, gesture_color, 1)
            cv2.putText(frame, f"State: {self.robot_state}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)

            cv2.imshow('Echo Robot - Vision System', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s') and self.robot_state == "IDLE":
                self.audio_trigger.put("manual")
            elif key == ord('g'):
                current_gesture = self.gesture_detector.get_gesture()
                if current_gesture != "none" and self.robot_state == "IDLE":
                    self.handle_gesture_command(current_gesture)
                else:
                    print(f"{Fore.YELLOW}[GESTURE]{Style.RESET_ALL} No gesture detected.")

        self.wakeword.stop()
        self.audio_stream.stop()
        self.audio_trigger.put(None)
        self.gesture_detector.close()
        cap.stop()
        cv2.destroyAllWindows()

    def _set_idle(self):
        self.robot_state = "IDLE"


if __name__ == "__main__":
    robot = EchoRobot()
    robot.run()