"""EchoRobot — the main orchestrator that wires vision, audio, brain, and the
Raspberry Pi hardware bridge into one threaded real-time loop.

Threads:
  * main loop            — vision, gesture, HUD, servo tracking, key handling
  * wake word listener   — background "Echo" detection on the remote audio stream
  * audio pipeline worker — VAD record -> Whisper STT -> LLM brain -> response
  * sentinel worker      — periodic patrol scan when idle
"""

import logging
import queue
import threading
import time
from logging.handlers import RotatingFileHandler

import cv2
import numpy as np
import requests
import torch
import webrtcvad
from colorama import Fore, Style, init
from transformers import AutoProcessor, WhisperForConditionalGeneration
from ultralytics import YOLO

from echo import rpi_client
from echo.audio.stream import RemoteAudioStream
from echo.audio.wakeword import WakeWordListener
from echo.brain import llm, safety
from echo.capture.video import ThreadedVideoCapture
from echo.config import (
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    RPI_AUDIO_STREAM,
    RPI_SPEAK_URL,
    RPI_VIDEO_STREAM,
    VISION_MODEL_PATH,
    WHISPER_BASE_MODEL,
    YOLO_CONF_THRESHOLD,
)
from echo.conversation import ConversationHistory
from echo.vision.gesture import GestureDetector

init(autoreset=True)

WAKE_GREETING = "Hi, Echo here. What kind of help do you need today?"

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


class EchoRobot:
    def __init__(self):
        print("Initializing Echo Robot Systems...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self._context_lock  = threading.Lock()
        self._visual_context = []

        # 1. Vision
        print("Loading Vision Module (YOLO)...")
        self.vision_model = YOLO(VISION_MODEL_PATH)

        # 2. STT — Whisper-medium on CPU
        print("Loading Audio Module (Whisper-medium on CPU)...")
        self.stt_device = "cpu"
        self.stt_model = WhisperForConditionalGeneration.from_pretrained(
            WHISPER_BASE_MODEL, torch_dtype=torch.float32, low_cpu_mem_usage=True)
        self.stt_processor = AutoProcessor.from_pretrained(WHISPER_BASE_MODEL)

        # 3. LLM — Ollama API
        print(f"Connecting to Ollama LLM ({OLLAMA_MODEL})...")
        self.ollama_model = OLLAMA_MODEL
        try:
            r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            if OLLAMA_MODEL not in models:
                matched = [m for m in models if OLLAMA_MODEL.split(":")[0] in m]
                if matched:
                    self.ollama_model = matched[0]
                    print(f"{Fore.YELLOW}[LLM]{Style.RESET_ALL} Using '{self.ollama_model}'")
                else:
                    print(f"{Fore.RED}[LLM ERROR]{Style.RESET_ALL} "
                          f"Model '{OLLAMA_MODEL}' not found! Available: {models}")
            print(f"{Fore.GREEN}[LLM]{Style.RESET_ALL} "
                  f"Ollama connected ✓ — model: {self.ollama_model}")
        except requests.ConnectionError:
            print(f"{Fore.RED}[LLM ERROR]{Style.RESET_ALL} "
                  f"Cannot connect to Ollama at {OLLAMA_BASE_URL}")
            print("  → Make sure Ollama is running: ollama serve")

        # Conversation history (multi-turn memory)
        self.conv_history = ConversationHistory()

        # 4. Gesture
        print("Loading Gesture Module (MediaPipe)...")
        self.gesture_detector = GestureDetector()

        # 5. Remote audio stream (from RPi USB mic)
        print("Connecting to Remote Audio Stream (RPi mic)...")
        self.audio_stream = RemoteAudioStream(RPI_AUDIO_STREAM)

        # 6. Wake word
        print("Loading Wake Word Module (openwakeword)...")
        self.wakeword = WakeWordListener(
            audio_stream=self.audio_stream, sensitivity=0.4, debug=True)

        # 7. Threading
        self.audio_trigger  = queue.Queue()
        self.response_queue = queue.Queue()
        self.robot_state    = "IDLE"
        self._palm_greeted   = False
        self._palm_lost_time = None
        self._greet_cooldown = 0.0
        self._PALM_LOST_GRACE  = 3.0
        self._GREET_COOLDOWN_S = 10.0
        self._last_servo_cmd   = ""
        self._last_servo_time  = 0.0
        self._person_cx        = None
        self._patrol_interrupt  = False

        # 8. Rotating logger
        log_handler = RotatingFileHandler(
            'robot_history.log', maxBytes=5 * 1024 * 1024, backupCount=3)
        logging.basicConfig(handlers=[log_handler], level=logging.INFO,
                            format='%(asctime)s | %(message)s')
        self.logger = logging.getLogger('echo')

        print(f"{Fore.GREEN}{Style.BRIGHT}Robot Systems Online!{Style.RESET_ALL}")
        print(f"  Say {Fore.CYAN}'Hey Echo'{Style.RESET_ALL} or press "
              f"{Fore.CYAN}'s'{Style.RESET_ALL} to speak")
        print(f"  Press {Fore.YELLOW}'g'{Style.RESET_ALL} for gesture, "
              f"{Fore.RED}'q'{Style.RESET_ALL} to quit")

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
            for box, cls, conf in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf, strict=False):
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
    # LLM brain (delegates to echo.brain.llm + echo.brain.safety)
    # ------------------------------------------------------------------
    def query_brain(self, visual_context, user_input):
        return llm.query_brain(
            ollama_model=self.ollama_model,
            conv_history=self.conv_history,
            visual_context=visual_context,
            user_input=user_input,
            on_error=self.speak_async,
        )

    # ------------------------------------------------------------------
    # TTS
    # ------------------------------------------------------------------
    def _play_greeting(self):
        """Play the wake word greeting via RPi Bluetooth speaker (blocks until done)."""
        try:
            clean_text = safety.clean_speech_text(WAKE_GREETING)
            print(f"{Fore.CYAN}{Style.BRIGHT}[ECHO]{Style.RESET_ALL} {clean_text}")

            # Small delay to ensure RPi audio subsystem is ready
            time.sleep(0.1)

            resp = rpi_client.post_speak(clean_text)
            if resp.status_code != 200:
                print(f"{Fore.RED}[TTS ERROR] Greeting returned status "
                      f"{resp.status_code}{Style.RESET_ALL}")
        except Exception as e:
            print(f"[TTS ERROR] Greeting failed: {e}")

    def speak_async(self, text):
        clean_text = safety.clean_speech_text(text)
        if not clean_text:
            return

        def _speak():
            try:
                self.wakeword.pause()  # prevent self-triggering
                print(f"{Fore.BLUE}{Style.BRIGHT}[🔊 SPEAKING]{Style.RESET_ALL} {clean_text}")
                resp = rpi_client.post_speak(clean_text)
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

    # ------------------------------------------------------------------
    # RPi hardware bridge (delegates to echo.rpi_client)
    # ------------------------------------------------------------------
    def send_motor_command(self, command):
        rpi_client.send_motor_command(command)

    def send_servo_command(self, direction):
        rpi_client.send_servo_command(direction)

    def send_eye_state(self, state):
        rpi_client.send_eye_state(state)

    # ------------------------------------------------------------------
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

                # STT hallucination filter — bracketed artifacts (e.g. "[music]")
                if safety.has_transcript_artifact(transcript):
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} "
                          f"Whisper artifact: '{transcript}', ignoring.")
                    self.robot_state = "IDLE"
                    self.audio_stream.flush()
                    time.sleep(3.0)
                    self.wakeword.resume()
                    continue

                # STT hallucination filter — blank / too short / repetitive
                if safety.is_stt_hallucination(transcript):
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} "
                          f"Blank/noise/repetitive: '{transcript}', ignoring.")
                    self.robot_state = "IDLE"
                    self.wakeword.resume()
                    continue

                print(f"\n{Fore.CYAN}{Style.BRIGHT}USER ({trigger_source}):"
                      f"{Style.RESET_ALL} {transcript}")

                current_gesture = self.gesture_detector.get_gesture()
                user_input      = f"voice: {transcript}"
                if current_gesture != "none":
                    user_input += f" | gesture: {current_gesture}"

                context_snapshot = self.visual_context

                raw_output = self.query_brain(context_snapshot, user_input)
                if raw_output is None:
                    self.robot_state = "IDLE"
                    self.wakeword.resume()
                    continue

                # Pass visual context for hallucination check
                intent, resp_text, cmd_text = safety.parse_llm_output(
                    raw_output, transcript, context_snapshot)

                # Add to conversation history
                self.conv_history.add_turn(user_input, raw_output)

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
        print(f"{Fore.CYAN}[VIDEO]{Style.RESET_ALL} "
              f"Connecting to RPi stream: {RPI_VIDEO_STREAM}")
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

            # Write via the thread-safe setter.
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
                            self.audio_stream.flush()  # discard robot speech captured by mic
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
                intent, resp_text, cmd_text, user_input, source = \
                    self.response_queue.get_nowait()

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
