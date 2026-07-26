"""
Echo Conversation Test — Standalone Script (v3 — Ollama + All Fixes)
=====================================================================
Tests the LLM + Whisper STT + TTS conversation pipeline WITHOUT Raspberry Pi.
Uses Ollama local server for LLM (llama3.2:3b) with native conversation history.

Usage:
    python scripts/echo_conversation_test.py
    python scripts/echo_conversation_test.py --text-only   # skip STT, type only
    python scripts/echo_conversation_test.py --list-devices # show mic devices

Fixed Issues (from conversation analysis):
    #1  Object hallucination — few-shot examples + post-validation
    #2  Wrong object counting — pre-computed counts injected into prompt
    #3  Spatial context → wrong commands — phrase-based matching
    #4  Template text leaking — abstract placeholders + post-filter
    #5  Whisper misrecognition — expanded hallucination filter
    #6  Response inconsistency — temperature 0.25 + repetition_penalty
    #7  No conversation memory — Ollama native message history (last 4 turns)
    #8  Duplicate _contains_movement_intent — word-boundary regex
    #9  Response format degradation — robust fallback parsing
"""

import numpy as np
import re
import time
import logging
import sys
import os
import threading
import argparse
import json
import requests
from collections import deque
from datetime import datetime

# Optional imports — graceful degradation
HAS_SOUNDDEVICE = False
HAS_WEBRTCVAD = False
HAS_WHISPER = False

try:
    import sounddevice as sd
    HAS_SOUNDDEVICE = True
except ImportError:
    pass

try:
    import pyttsx3
except ImportError:
    print("[ERROR] pyttsx3 not installed. Run: pip install pyttsx3")
    sys.exit(1)

try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    pass

try:
    import torch
    from transformers import WhisperForConditionalGeneration, AutoProcessor
    HAS_WHISPER = True
except ImportError:
    pass

from colorama import Fore, Style, init as colorama_init
colorama_init(autoreset=True)

# ============================================================================
# CONFIGURATION
# ============================================================================
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL    = "llama3.2:3b"
WHISPER_BASE_MODEL = "openai/whisper-medium"

VALID_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP", "NONE"}

# FIX #3: Phrase-based movement triggers instead of single words.
MOVEMENT_PHRASES = [
    "move forward", "go forward", "advance",
    "move backward", "go backward", "move back", "go back", "reverse", "retreat",
    "turn left", "go left", "move left",
    "turn right", "go right", "move right",
    "stop now", "please stop", "halt",
]

# Single-word fallbacks — only used with word-boundary regex
MOVEMENT_SINGLE_WORDS = {
    "forward", "backward", "stop", "halt",
}

# FIX #4: Template / placeholder patterns that should NEVER be spoken
TEMPLATE_PATTERNS = [
    r"your (?:natural )?(?:spoken )?response here",
    r"always a complete sentence",
    r"YOUR_SPOKEN_REPLY",
    r"a natural,? complete spoken sentence",
    r"insert response",
    r"your reply here",
]
TEMPLATE_REGEX = re.compile("|".join(TEMPLATE_PATTERNS), re.IGNORECASE)

# FIX #5: Expanded Whisper hallucination patterns
WHISPER_HALLUCINATION_PATTERNS = {
    "blank audio", "silence", "you", "thank you",
    "thanks for watching", "music", "applause",
    "faint buzzing", "buzzing", "humming",
    "thank you for watching", "subscribe",
    "like and subscribe", "see you next time",
    "bye", "the end", "thanks",
}

# Max conversation history turns to keep (FIX #7)
MAX_HISTORY_TURNS = 4

# ============================================================================
# LOGGING
# ============================================================================
logging.basicConfig(
    filename="conversation_test.log",
    level=logging.INFO,
    format="%(asctime)s | %(message)s",
)
logger = logging.getLogger("echo_test")


# ============================================================================
# LOCAL MIC RECORDER
# ============================================================================
class LocalMicRecorder:
    """Record from local microphone using sounddevice + webrtcvad."""

    def __init__(self, device_index=None, sample_rate=16000):
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.available = HAS_SOUNDDEVICE and HAS_WEBRTCVAD

    def list_devices(self):
        if not HAS_SOUNDDEVICE:
            print(f"{Fore.YELLOW}[MIC]{Style.RESET_ALL} sounddevice not installed — voice input disabled")
            return
        print(f"\n{Fore.CYAN}{'='*50}")
        print(f"Available Audio Input Devices")
        print(f"{'='*50}{Style.RESET_ALL}")
        devices = sd.query_devices()
        for i, d in enumerate(devices):
            if d['max_input_channels'] > 0:
                marker = " <<<" if i == (self.device_index or sd.default.device[0]) else ""
                print(f"  [{i}] {d['name']} "
                      f"(in:{d['max_input_channels']}, "
                      f"rate:{d['default_samplerate']:.0f}Hz){marker}")
        print()

    def record_with_vad(self, silence_threshold=2.5, max_duration=8):
        if not self.available:
            print(f"{Fore.RED}[MIC]{Style.RESET_ALL} Voice recording not available "
                  f"(sounddevice={'✓' if HAS_SOUNDDEVICE else '✗'}, "
                  f"webrtcvad={'✓' if HAS_WEBRTCVAD else '✗'})")
            return np.array([], dtype=np.float32)

        sample_rate    = self.sample_rate
        vad            = webrtcvad.Vad(3)
        chunk_duration = 0.03
        chunk_size     = int(sample_rate * chunk_duration)
        frames         = []
        speech_frames  = 0
        silence_chunks = 0
        max_silence    = int(silence_threshold / chunk_duration)
        max_chunks     = int(max_duration / chunk_duration)
        speaking       = False
        min_speech     = int(0.5 / chunk_duration)

        print(f"\n{Fore.CYAN}[LISTENING]{Style.RESET_ALL} Speak now... "
              f"(auto-stops after {silence_threshold}s silence, max {max_duration}s)")

        try:
            with sd.InputStream(
                samplerate=sample_rate, channels=1, dtype="int16",
                blocksize=chunk_size, device=self.device_index,
            ) as stream:
                while len(frames) < max_chunks:
                    data, _ = stream.read(chunk_size)
                    chunk = data.flatten()
                    try:
                        is_speech = vad.is_speech(chunk.tobytes(), sample_rate)
                    except Exception:
                        is_speech = False
                    if is_speech:
                        speaking = True
                        silence_chunks = 0
                        speech_frames += 1
                        frames.append(chunk)
                    elif speaking:
                        silence_chunks += 1
                        frames.append(chunk)
                        if silence_chunks > max_silence:
                            print(f"{Fore.GREEN}[VAD]{Style.RESET_ALL} "
                                  f"Speech ended ({len(frames) * chunk_duration:.1f}s)")
                            break
        except Exception as e:
            print(f"{Fore.RED}[MIC ERROR]{Style.RESET_ALL} {e}")
            return np.array([], dtype=np.float32)

        if speech_frames < min_speech:
            print(f"{Fore.YELLOW}[VAD]{Style.RESET_ALL} Too short — ignoring.")
            return np.array([], dtype=np.float32)
        if not frames:
            print(f"{Fore.YELLOW}[VAD]{Style.RESET_ALL} No speech detected.")
            return np.array([], dtype=np.float32)

        audio = np.concatenate(frames).flatten().astype(np.float32) / 32768.0
        return audio


# ============================================================================
# LOCAL TTS
# ============================================================================
class LocalTTS:
    """Text-to-speech via pyttsx3 (offline)."""

    def __init__(self, rate=160, voice_index=1):
        self.rate = rate
        self.voice_index = voice_index
        self._lock = threading.Lock()

    def speak(self, text):
        if not text:
            return
        with self._lock:
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                voices = engine.getProperty("voices")
                if self.voice_index < len(voices):
                    engine.setProperty("voice", voices[self.voice_index].id)
                print(f"{Fore.BLUE}{Style.BRIGHT}[🔊 SPEAKING]{Style.RESET_ALL} {text}")
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"{Fore.RED}[TTS ERROR]{Style.RESET_ALL} {e}")

    def speak_async(self, text):
        if not text:
            return
        threading.Thread(target=self.speak, args=(text,), daemon=True).start()

    def list_voices(self):
        engine = pyttsx3.init()
        voices = engine.getProperty("voices")
        print(f"\n{Fore.CYAN}{'='*50}")
        print(f"Available TTS Voices")
        print(f"{'='*50}{Style.RESET_ALL}")
        for i, v in enumerate(voices):
            marker = " <<<" if i == self.voice_index else ""
            print(f"  [{i}] {v.name} ({v.id}){marker}")
        engine.stop()
        print()


# ============================================================================
# CONVERSATION HISTORY (FIX #7 — Native Ollama messages format)
# ============================================================================
class ConversationHistory:
    """Sliding window buffer for multi-turn conversation context.
    
    Stores messages in Ollama-native format: [{"role": ..., "content": ...}]
    """

    def __init__(self, max_turns=MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self._history = deque(maxlen=max_turns)

    def add_turn(self, user_msg: str, assistant_msg: str):
        self._history.append({
            "user": user_msg,
            "assistant": assistant_msg,
        })

    def get_messages(self):
        """Return history as list of Ollama-compatible messages."""
        messages = []
        for turn in self._history:
            messages.append({"role": "user", "content": turn["user"]})
            messages.append({"role": "assistant", "content": turn["assistant"]})
        return messages

    def clear(self):
        self._history.clear()

    def __len__(self):
        return len(self._history)


# ============================================================================
# CONVERSATION BRAIN — OLLAMA + ALL FIXES
# ============================================================================
class EchoBrain:
    """LLM conversation engine using Ollama API with all 9 fixes."""

    def __init__(self, debug=True, ollama_url=OLLAMA_BASE_URL, model=OLLAMA_MODEL):
        self.debug = debug
        self.ollama_url = ollama_url
        self.model = model
        self.history = ConversationHistory()

        # Whisper STT (optional — only loaded if available)
        self.stt_model = None
        self.stt_processor = None
        self.stt_device = "cpu"

        # --- Verify Ollama connection ---
        print(f"{Fore.YELLOW}[INIT]{Style.RESET_ALL} Connecting to Ollama at {ollama_url}...")
        try:
            r = requests.get(f"{ollama_url}/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            if model not in models:
                # Try partial match
                matched = [m for m in models if model.split(":")[0] in m]
                if matched:
                    self.model = matched[0]
                    print(f"{Fore.YELLOW}[INIT]{Style.RESET_ALL} "
                          f"Exact model '{model}' not found, using '{self.model}'")
                else:
                    print(f"{Fore.RED}[INIT]{Style.RESET_ALL} "
                          f"Model '{model}' not found! Available: {models}")
                    sys.exit(1)
            print(f"{Fore.GREEN}[INIT]{Style.RESET_ALL} "
                  f"Ollama connected ✓ — model: {self.model}")
        except requests.ConnectionError:
            print(f"{Fore.RED}[INIT]{Style.RESET_ALL} "
                  f"Cannot connect to Ollama at {ollama_url}")
            print(f"  → Make sure Ollama is running: ollama serve")
            sys.exit(1)

        # --- Load Whisper STT (optional) ---
        if HAS_WHISPER:
            print(f"{Fore.YELLOW}[INIT]{Style.RESET_ALL} "
                  f"Loading Whisper STT ({WHISPER_BASE_MODEL}) on CPU...")
            try:
                self.stt_model = WhisperForConditionalGeneration.from_pretrained(
                    WHISPER_BASE_MODEL, torch_dtype=torch.float32, low_cpu_mem_usage=True)
                self.stt_processor = AutoProcessor.from_pretrained(WHISPER_BASE_MODEL)
                print(f"{Fore.GREEN}[INIT]{Style.RESET_ALL} Whisper loaded ✓")
            except Exception as e:
                print(f"{Fore.YELLOW}[INIT]{Style.RESET_ALL} "
                      f"Whisper failed to load: {e} — voice input disabled")
        else:
            print(f"{Fore.YELLOW}[INIT]{Style.RESET_ALL} "
                  f"Whisper not available (torch/transformers not installed) — text-only mode")

    # ------------------------------------------------------------------
    # STT — Whisper transcription (FIX #5: expanded hallucination filter)
    # ------------------------------------------------------------------
    def transcribe(self, audio_data):
        """Transcribe audio using Whisper. Returns transcript string or None."""
        if self.stt_model is None:
            print(f"{Fore.RED}[STT]{Style.RESET_ALL} Whisper not loaded")
            return None
        if audio_data.size == 0:
            return None
        try:
            input_features = self.stt_processor(
                audio_data, sampling_rate=16000, return_tensors="pt"
            ).input_features.to(self.stt_device).to(torch.float32)

            predicted_ids = self.stt_model.generate(
                input_features,
                attention_mask=torch.ones(
                    input_features.shape[:2], dtype=torch.long, device=self.stt_device),
                language="en", task="transcribe",
                suppress_tokens=[], forced_decoder_ids=None,
            )
            transcript = self.stt_processor.batch_decode(
                predicted_ids, skip_special_tokens=True)[0].strip()

            if not transcript:
                return None

            # FIX #5: Detect [Music], [faint buzzing], (blank audio), etc.
            if re.search(r'[\[\(].*[\]\)]', transcript):
                print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} "
                      f"Whisper artifact: '{transcript}', ignoring.")
                return None

            cleaned = re.sub(r'[_.]', ' ', transcript).strip().lower()
            if cleaned in WHISPER_HALLUCINATION_PATTERNS or len(cleaned) <= 2:
                print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} "
                      f"Blank/noise: '{transcript}', ignoring.")
                return None

            # FIX #5: Detect repetitive hallucinations
            words = cleaned.split()
            if len(words) >= 4:
                pattern = ' '.join(words[:2])
                if cleaned.count(pattern) >= 3:
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} "
                          f"Repetitive hallucination: '{transcript}', ignoring.")
                    return None

            return transcript
        except Exception as e:
            print(f"{Fore.RED}[STT ERROR]{Style.RESET_ALL} {e}")
            return None

    # ------------------------------------------------------------------
    # FIX #8 + #3: Movement intent detection
    # ------------------------------------------------------------------
    @staticmethod
    def _contains_movement_intent(transcript: str) -> bool:
        text_lower = transcript.lower()
        for phrase in MOVEMENT_PHRASES:
            if phrase in text_lower:
                return True
        for word in MOVEMENT_SINGLE_WORDS:
            if re.search(rf'\b{word}\b', text_lower):
                return True
        return False

    @staticmethod
    def _extract_direct_command(transcript: str):
        t = transcript.lower()
        if "move forward" in t or "go forward" in t or "advance" in t:
            return "FORWARD"
        if "move back" in t or "go back" in t or "reverse" in t or "retreat" in t:
            return "BACKWARD"
        if "turn left" in t or "go left" in t or "move left" in t:
            return "LEFT"
        if "turn right" in t or "go right" in t or "move right" in t:
            return "RIGHT"
        if re.search(r'\bstop\b', t) or re.search(r'\bhalt\b', t):
            return "STOP"
        if re.search(r'\bforward\b', t):
            return "FORWARD"
        if re.search(r'\bbackward\b', t):
            return "BACKWARD"
        return None

    # ------------------------------------------------------------------
    # FIX #2: Pre-compute object counts
    # ------------------------------------------------------------------
    @staticmethod
    def _build_context_block(visual_context):
        if not visual_context:
            return (
                "Detected objects: NONE (camera sees nothing)\n\n"
                "STRICT RULE: You CANNOT see anything. Do NOT mention any objects. "
                "Tell the user there are no objects visible."
            )
        obj_counts = {}
        for obj in visual_context:
            name = obj.split("(")[0].strip().lower()
            obj_counts[name] = obj_counts.get(name, 0) + 1

        obj_lines = "\n".join(f"  {i+1}. {obj}" for i, obj in enumerate(visual_context))
        count_parts = [f"{count} {name}{'s' if count > 1 else ''}" for name, count in obj_counts.items()]
        count_summary = ", ".join(count_parts)
        total = len(visual_context)

        return (
            f"DETECTED OBJECTS ({total} total: {count_summary}):\n{obj_lines}\n\n"
            f"COUNT SUMMARY: {count_summary} = {total} objects total.\n"
            f"When asked 'how many', use these EXACT numbers.\n\n"
            f"STRICT RULES:\n"
            f"- ONLY reference objects from the list above.\n"
            f"- NEVER mention objects not in this list.\n"
            f"- If user asks 'how many persons', answer: {obj_counts.get('person', 0)}.\n"
            f"- If user asks 'how many objects', answer: {total}."
        )

    # ------------------------------------------------------------------
    # FIX #1: Post-validation for hallucinated objects
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_response_objects(response_text, visual_context):
        if not visual_context:
            return True, []
        context_names = set()
        for obj in visual_context:
            name = obj.split("(")[0].strip().lower()
            context_names.add(name)
            if name == "cell phone":
                context_names.update(["phone", "cellphone"])
            if name == "person":
                context_names.update(["people", "someone", "individual"])

        all_yolo_objects = {
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
            "truck", "boat", "traffic light", "fire hydrant", "stop sign",
            "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
            "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
            "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
            "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
            "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
            "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
            "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
            "couch", "potted plant", "bed", "dining table", "toilet", "tv",
            "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
            "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
            "scissors", "teddy bear", "hair drier", "toothbrush",
            "table", "phone", "sofa",
        }
        response_lower = response_text.lower()
        hallucinated = []
        for obj in all_yolo_objects:
            if obj in response_lower and obj not in context_names:
                if re.search(rf'\b{re.escape(obj)}\b', response_lower):
                    hallucinated.append(obj)
        return len(hallucinated) == 0, hallucinated

    # ------------------------------------------------------------------
    # LLM QUERY via OLLAMA API (replaces transformers)
    # ------------------------------------------------------------------
    def query_brain(self, visual_context, user_input, temperature=0.25,
                    top_p=0.9, max_new_tokens=120):
        """Send query to Ollama with conversation history."""
        try:
            print(f"{Fore.YELLOW}[BRAIN]{Style.RESET_ALL} Querying Ollama ({self.model})...")

            has_movement_intent = self._contains_movement_intent(user_input)
            movement_note = (
                "The user explicitly requested a movement. A movement command MAY be appropriate."
                if has_movement_intent else
                "The user did NOT request any movement. The <command> MUST be NONE."
            )

            context_block = self._build_context_block(visual_context)

            # FIX #4 + #1 + #6: Improved system prompt
            system_prompt = (
                "You are Echo, a helpful robot assistant with a camera and motor control.\n"
                "You MUST reply using ONLY this exact XML format:\n\n"
                "<response>YOUR_REPLY</response>\n"
                "<command>FORWARD|BACKWARD|LEFT|RIGHT|STOP|NONE</command>\n\n"
                "RESPONSE RULES:\n"
                "- Write a natural, helpful spoken sentence.\n"
                "- ONLY describe objects from the detected objects list.\n"
                "- NEVER invent or assume objects not in the list.\n"
                "- If no objects are detected, say you cannot see anything.\n\n"
                "COMMAND RULES:\n"
                "- FORWARD  : user says 'move forward', 'go forward'\n"
                "- BACKWARD : user says 'go back', 'reverse'\n"
                "- LEFT     : user says 'turn left', 'go left'\n"
                "- RIGHT    : user says 'turn right', 'go right'\n"
                "- STOP     : user says 'stop', 'halt'\n"
                "- NONE     : for ALL other inputs (questions, greetings, descriptions)\n\n"
                f"MOVEMENT GUIDANCE: {movement_note}\n\n"
                "EXAMPLES:\n"
                "---\n"
                "Context: person (center, close, conf:0.90)\n"
                "User: how many person in the camera?\n"
                "Reply: <response>I can see one person right in front of me.</response><command>NONE</command>\n"
                "---\n"
                "Context: person (center, close), cell phone (left, nearby)\n"
                "User: what objects do you see?\n"
                "Reply: <response>I can see a person in the center and a cell phone to my left.</response><command>NONE</command>\n"
                "---\n"
                "Context: person (center, close)\n"
                "User: move forward\n"
                "Reply: <response>Moving forward now.</response><command>FORWARD</command>\n"
                "---"
            )

            user_message = (
                f"{context_block}\n\n"
                f"User said: {user_input}\n\n"
                "Reply ONLY in the XML format shown above."
            )

            # FIX #7: Build messages with conversation history (Ollama native)
            messages = [{"role": "system", "content": system_prompt}]
            messages.extend(self.history.get_messages())
            messages.append({"role": "user", "content": user_message})

            # Debug: print messages
            if self.debug:
                print(f"\n{Fore.MAGENTA}{'─'*60}")
                print(f"[DEBUG] MESSAGES TO OLLAMA ({len(messages)} messages):")
                print(f"{'─'*60}{Style.RESET_ALL}")
                for i, m in enumerate(messages):
                    role_color = {
                        "system": Fore.YELLOW,
                        "user": Fore.CYAN,
                        "assistant": Fore.GREEN,
                    }.get(m["role"], Fore.WHITE)
                    content_preview = m["content"][:200] + "..." if len(m["content"]) > 200 else m["content"]
                    print(f"  [{i}] {role_color}{m['role']}{Style.RESET_ALL}: {content_preview}")
                print(f"{Fore.MAGENTA}{'─'*60}{Style.RESET_ALL}\n")

            # --- Call Ollama API ---
            t_start = time.time()
            payload = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": max_new_tokens,
                    "repeat_penalty": 1.15,
                },
            }

            r = requests.post(
                f"{self.ollama_url}/api/chat",
                json=payload,
                timeout=60,
            )
            r.raise_for_status()
            result = r.json()
            t_elapsed = time.time() - t_start

            raw_output = result.get("message", {}).get("content", "").strip()

            # Debug: print raw output
            if self.debug:
                eval_count = result.get("eval_count", "?")
                print(f"\n{Fore.GREEN}{'─'*60}")
                print(f"[DEBUG] RAW OLLAMA OUTPUT ({eval_count} tokens, {t_elapsed:.2f}s):")
                print(f"{'─'*60}{Style.RESET_ALL}")
                print(raw_output)
                print(f"{Fore.GREEN}{'─'*60}{Style.RESET_ALL}\n")

            return raw_output

        except requests.ConnectionError:
            print(f"\n{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} "
                  f"Lost connection to Ollama at {self.ollama_url}")
            return None
        except requests.Timeout:
            print(f"\n{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} "
                  f"Ollama request timed out (>60s)")
            return None
        except Exception as e:
            print(f"\n{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} LLM inference failed: {e}")
            import traceback
            traceback.print_exc()
            return None

    # ------------------------------------------------------------------
    # Parse LLM output (FIX #9 + #1)
    # ------------------------------------------------------------------
    def parse_llm_output(self, raw_output: str, transcript: str = "",
                         visual_context=None):
        warnings = []

        def extract_tag(text, tag):
            match = re.search(f'<{tag}>(.*?)</{tag}>', text, re.DOTALL | re.IGNORECASE)
            return match.group(1).strip() if match else None

        # FIX #9: Robust response extraction
        response_text = extract_tag(raw_output, "response")
        if response_text is None:
            cleaned = re.sub(r'<command>.*?</command>', '', raw_output, flags=re.DOTALL)
            cleaned = re.sub(r'<[^>]+>', '', cleaned).strip()
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()
            if cleaned and len(cleaned) > 3:
                response_text = cleaned
                warnings.append("WARN: No <response> tag found, using fallback")
            else:
                response_text = "I'm sorry, I couldn't process that properly."
                warnings.append("WARN: No usable response text found")

        raw_command = extract_tag(raw_output, "command") or ""
        command = raw_command.strip().upper()
        if command not in VALID_COMMANDS:
            if command:
                warnings.append(f"WARN: Unknown command '{command}' → NONE")
            command = "NONE"

        # Safety Layer: no movement intent → force NONE
        if command != "NONE" and not self._contains_movement_intent(transcript):
            warnings.append(f"SAFETY: Command '{command}' blocked — no movement in transcript")
            command = "NONE"

        # Override: user's words are final arbiter
        if self._contains_movement_intent(transcript):
            direct_cmd = self._extract_direct_command(transcript)
            if direct_cmd and direct_cmd != command:
                warnings.append(f"OVERRIDE: LLM='{command}' → User='{direct_cmd}'")
                command = direct_cmd

        # FIX #4: Template text detection
        if TEMPLATE_REGEX.search(response_text):
            warnings.append("TEMPLATE: Detected template text, replacing")
            response_text = "I'm here to help. What would you like to know?"

        # FIX #1: Hallucination detection
        if visual_context is not None:
            is_valid, hallucinated = self._validate_response_objects(response_text, visual_context)
            if not is_valid:
                warnings.append(f"HALLUCINATION: Response mentions {hallucinated}")

        for w in warnings:
            color = Fore.RED if "HALLUCINATION" in w else Fore.YELLOW
            print(f"{color}[{w.split(':')[0]}]{Style.RESET_ALL} {':'.join(w.split(':')[1:])}")

        intent = "COMMAND" if command != "NONE" else "QUERY"
        return intent, response_text, command, warnings

    # ------------------------------------------------------------------
    # Clean speech text (FIX #4)
    # ------------------------------------------------------------------
    @staticmethod
    def clean_speech_text(text):
        match = re.search(r'<response>(.*?)</response>', text, re.DOTALL)
        if match:
            text = match.group(1).strip()
        else:
            text = re.sub(r'<command>.*?</command>', '', text, flags=re.DOTALL)
            text = re.sub(r'<[^>]+>', '', text)

        lines = []
        for line in text.split('\n'):
            s = line.strip()
            if not s or s.startswith('###'):
                continue
            if re.match(r'^(Motor Command|Command|Intent)\s*:', s, re.I):
                continue
            if re.match(r'^(FORWARD|BACKWARD|LEFT|RIGHT|STOP|NONE|QUERY|COMMAND)$', s, re.I):
                continue
            lines.append(s)

        result = re.sub(r'\s+', ' ', ' '.join(lines)).strip()
        if re.match(r'^\d+$', result):
            return ""
        if TEMPLATE_REGEX.search(result):
            return ""
        return result


# ============================================================================
# CONVERSATION LOOP
# ============================================================================
def print_banner():
    print(f"\n{Fore.CYAN}{Style.BRIGHT}")
    print("╔══════════════════════════════════════════════════╗")
    print("║    ECHO CONVERSATION TEST (v3 — Ollama)         ║")
    print("║  All 9 Fixes + Native Conversation History      ║")
    print("╚══════════════════════════════════════════════════╝")
    print(f"{Style.RESET_ALL}")


def print_help():
    print(f"""
{Fore.CYAN}Commands:{Style.RESET_ALL}
  {Fore.GREEN}Enter{Style.RESET_ALL}         — Record voice from mic
  {Fore.GREEN}type: <msg>{Style.RESET_ALL}   — Send text directly (skip STT)
  {Fore.GREEN}ctx: <objs>{Style.RESET_ALL}   — Set visual context (comma-separated)
  {Fore.GREEN}ctx: clear{Style.RESET_ALL}    — Clear visual context
  {Fore.GREEN}history{Style.RESET_ALL}       — Show conversation history
  {Fore.GREEN}clear{Style.RESET_ALL}         — Clear conversation history
  {Fore.GREEN}debug{Style.RESET_ALL}         — Toggle debug mode
  {Fore.GREEN}temp <val>{Style.RESET_ALL}    — Set temperature (default: 0.25)
  {Fore.GREEN}tokens <n>{Style.RESET_ALL}    — Set max_new_tokens (default: 120)
  {Fore.GREEN}devices{Style.RESET_ALL}       — List audio input devices
  {Fore.GREEN}voices{Style.RESET_ALL}        — List TTS voices
  {Fore.GREEN}mic <id>{Style.RESET_ALL}      — Switch mic device
  {Fore.GREEN}replay{Style.RESET_ALL}        — Replay last query
  {Fore.GREEN}help{Style.RESET_ALL}          — Show this help
  {Fore.GREEN}quit{Style.RESET_ALL}          — Exit
""")


def _print_result(conv_id, intent, resp_text, cmd_text, transcript, warnings=None):
    intent_colors = {"QUERY": Fore.CYAN, "COMMAND": Fore.MAGENTA}
    intent_color = intent_colors.get(intent, Fore.WHITE)
    print(f"\n{Fore.YELLOW}{'='*60}")
    print(f"  Conversation #{conv_id}")
    print(f"{'='*60}{Style.RESET_ALL}")
    print(f"  {Fore.WHITE}Transcript:{Style.RESET_ALL}  {transcript}")
    print(f"  {intent_color}{Style.BRIGHT}Intent:{Style.RESET_ALL}       {intent}")
    print(f"  {Fore.GREEN}{Style.BRIGHT}Response:{Style.RESET_ALL}     {resp_text}")
    print(f"  {Fore.MAGENTA}{Style.BRIGHT}Command:{Style.RESET_ALL}      {Fore.RED}{cmd_text}{Style.RESET_ALL}")
    if warnings:
        print(f"  {Fore.YELLOW}Warnings:{Style.RESET_ALL}    {'; '.join(warnings)}")
    print(f"{Fore.YELLOW}{'='*60}{Style.RESET_ALL}\n")


def main():
    parser = argparse.ArgumentParser(description="Echo Conversation Test v3 (Ollama)")
    parser.add_argument("--no-debug", action="store_true", help="Disable debug output")
    parser.add_argument("--mic", type=int, default=None, help="Mic device index")
    parser.add_argument("--list-devices", action="store_true", help="List audio devices")
    parser.add_argument("--voice", type=int, default=1, help="TTS voice index")
    parser.add_argument("--no-tts", action="store_true", help="Disable TTS")
    parser.add_argument("--text-only", action="store_true", help="Text input only (no mic)")
    parser.add_argument("--ollama-url", default=OLLAMA_BASE_URL, help="Ollama server URL")
    parser.add_argument("--model", default=OLLAMA_MODEL, help="Ollama model name")
    args = parser.parse_args()

    if args.list_devices:
        recorder = LocalMicRecorder()
        recorder.list_devices()
        return

    print_banner()

    recorder = LocalMicRecorder(device_index=args.mic)
    tts      = LocalTTS(voice_index=args.voice) if not args.no_tts else None
    brain    = EchoBrain(
        debug=not args.no_debug,
        ollama_url=args.ollama_url,
        model=args.model,
    )

    # State
    visual_context  = []
    temperature     = 0.25
    max_new_tokens  = 120
    top_p           = 0.9
    last_context    = None
    last_input      = None
    conversation_id = 0
    text_only       = args.text_only or not recorder.available

    if text_only and not args.text_only:
        print(f"{Fore.YELLOW}[INFO]{Style.RESET_ALL} "
              f"Voice input unavailable, running in text-only mode.")
        print(f"  → Use 'type: <message>' or just type your message directly.\n")

    print(f"\n{Fore.GREEN}{Style.BRIGHT}All systems loaded!{Style.RESET_ALL}")
    print_help()

    if not text_only:
        recorder.list_devices()
    if tts:
        tts.list_voices()

    print(f"{Fore.CYAN}Model:{Style.RESET_ALL} {brain.model} (Ollama)")
    print(f"{Fore.CYAN}Visual Context:{Style.RESET_ALL} {'(none)' if not visual_context else visual_context}")
    print(f"{Fore.CYAN}Temperature:{Style.RESET_ALL} {temperature}")
    print(f"{Fore.CYAN}Max Tokens:{Style.RESET_ALL} {max_new_tokens}")
    print(f"{Fore.CYAN}Debug:{Style.RESET_ALL} {brain.debug}")
    print(f"{Fore.CYAN}History:{Style.RESET_ALL} {len(brain.history)} turns (max {MAX_HISTORY_TURNS})")
    print(f"{Fore.CYAN}Voice Input:{Style.RESET_ALL} {'Enabled' if not text_only else 'Disabled (text-only)'}")
    print()

    while True:
        try:
            prompt_text = (
                f"{Fore.CYAN}[{conversation_id}]{Style.RESET_ALL} "
                f"{'Type message' if text_only else 'Press Enter to speak, or type command'} > "
            )
            user_raw = input(prompt_text).strip()

            # ----- Command handling -----
            if user_raw.lower() in ("quit", "exit", "q"):
                print(f"\n{Fore.YELLOW}Goodbye!{Style.RESET_ALL}")
                break

            if user_raw.lower() == "help":
                print_help()
                continue

            if user_raw.lower() == "debug":
                brain.debug = not brain.debug
                print(f"{Fore.GREEN}Debug: {'ON' if brain.debug else 'OFF'}{Style.RESET_ALL}")
                continue

            if user_raw.lower() == "history":
                msgs = brain.history.get_messages()
                if not msgs:
                    print(f"{Fore.YELLOW}No conversation history.{Style.RESET_ALL}")
                else:
                    print(f"\n{Fore.CYAN}Conversation History ({len(msgs)//2} turns):{Style.RESET_ALL}")
                    for m in msgs:
                        role_color = Fore.CYAN if m["role"] == "user" else Fore.GREEN
                        content = m["content"][:120] + "..." if len(m["content"]) > 120 else m["content"]
                        print(f"  {role_color}{m['role']}:{Style.RESET_ALL} {content}")
                continue

            if user_raw.lower() == "clear":
                brain.history.clear()
                print(f"{Fore.GREEN}Conversation history cleared.{Style.RESET_ALL}")
                continue

            if user_raw.lower() == "devices":
                recorder.list_devices()
                continue

            if user_raw.lower() == "voices":
                if tts:
                    tts.list_voices()
                continue

            if user_raw.lower().startswith("mic "):
                try:
                    idx = int(user_raw.split()[1])
                    recorder.device_index = idx
                    print(f"{Fore.GREEN}Mic → [{idx}]{Style.RESET_ALL}")
                except (ValueError, IndexError):
                    print(f"{Fore.RED}Usage: mic <device_id>{Style.RESET_ALL}")
                continue

            if user_raw.lower().startswith("temp "):
                try:
                    val = float(user_raw.split()[1])
                    temperature = max(0.01, min(2.0, val))
                    print(f"{Fore.GREEN}Temperature → {temperature}{Style.RESET_ALL}")
                except (ValueError, IndexError):
                    print(f"{Fore.RED}Usage: temp <0.01-2.0>{Style.RESET_ALL}")
                continue

            if user_raw.lower().startswith("tokens "):
                try:
                    val = int(user_raw.split()[1])
                    max_new_tokens = max(10, min(512, val))
                    print(f"{Fore.GREEN}Max tokens → {max_new_tokens}{Style.RESET_ALL}")
                except (ValueError, IndexError):
                    print(f"{Fore.RED}Usage: tokens <10-512>{Style.RESET_ALL}")
                continue

            if user_raw.lower().startswith("ctx:"):
                ctx_val = user_raw[4:].strip()
                if ctx_val.lower() == "clear" or ctx_val == "":
                    visual_context = []
                    print(f"{Fore.GREEN}Visual context cleared.{Style.RESET_ALL}")
                else:
                    visual_context = [obj.strip() for obj in ctx_val.split(",") if obj.strip()]
                    print(f"{Fore.GREEN}Visual context set:{Style.RESET_ALL}")
                    for i, obj in enumerate(visual_context):
                        print(f"  {i+1}. {obj}")
                continue

            if user_raw.lower() == "replay":
                if last_context is None or last_input is None:
                    print(f"{Fore.YELLOW}No previous query to replay.{Style.RESET_ALL}")
                    continue
                print(f"{Fore.CYAN}[REPLAY]{Style.RESET_ALL} Re-running...")
                transcript = last_input
                raw_output = brain.query_brain(
                    last_context, f"voice: {transcript}",
                    temperature=temperature, top_p=top_p,
                    max_new_tokens=max_new_tokens)
                if raw_output is None:
                    continue
                intent, resp_text, cmd_text, warnings = brain.parse_llm_output(
                    raw_output, transcript, last_context)
                _print_result(conversation_id, intent, resp_text, cmd_text, transcript, warnings)
                clean_text = brain.clean_speech_text(resp_text)
                if tts and clean_text:
                    tts.speak(clean_text)
                logger.info(f"[{conversation_id}] REPLAY | Input: {transcript} | "
                            f"Context: {last_context} | Response: {resp_text} | "
                            f"Command: {cmd_text} | Warnings: {warnings}")
                conversation_id += 1
                continue

            # ----- Voice or Text input -----
            transcript = None

            if user_raw.lower().startswith("type:"):
                transcript = user_raw[5:].strip()
            elif text_only and user_raw:
                # In text-only mode, treat any non-command input as text
                transcript = user_raw
            elif not text_only and user_raw == "":
                # Empty input = record from mic
                audio_data = recorder.record_with_vad()
                if audio_data.size == 0:
                    continue
                print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} Transcribing...")
                transcript = brain.transcribe(audio_data)
                if transcript is None:
                    print(f"{Fore.YELLOW}[STT]{Style.RESET_ALL} No usable transcript.")
                    continue
            elif not text_only and user_raw:
                # Non-empty non-command input in voice mode = treat as text
                transcript = user_raw

            if not transcript:
                continue

            input_mode = "voice" if (not text_only and user_raw == "") else "text"
            print(f"\n{Fore.CYAN}{Style.BRIGHT}USER ({input_mode}):{Style.RESET_ALL} {transcript}")

            # ----- LLM Processing -----
            visual_context_snapshot = list(visual_context)
            user_input = f"voice: {transcript}"

            last_context = visual_context_snapshot
            last_input   = transcript

            raw_output = brain.query_brain(
                visual_context_snapshot, user_input,
                temperature=temperature, top_p=top_p,
                max_new_tokens=max_new_tokens)
            if raw_output is None:
                print(f"{Fore.RED}LLM returned None.{Style.RESET_ALL}")
                continue

            intent, resp_text, cmd_text, warnings = brain.parse_llm_output(
                raw_output, transcript, visual_context_snapshot)

            _print_result(conversation_id, intent, resp_text, cmd_text, transcript, warnings)

            # FIX #7: Add to conversation history (Ollama native format)
            brain.history.add_turn(user_input, raw_output)

            # TTS
            clean_text = brain.clean_speech_text(resp_text)
            if tts and clean_text:
                tts.speak(clean_text)

            # Log
            logger.info(
                f"[{conversation_id}] Input: {transcript} | "
                f"Context: {visual_context_snapshot} | Intent: {intent} | "
                f"Response: {resp_text} | Command: {cmd_text} | "
                f"Warnings: {warnings} | temp={temperature} | "
                f"history_turns={len(brain.history)}")
            conversation_id += 1

        except KeyboardInterrupt:
            print(f"\n\n{Fore.YELLOW}Interrupted. Type 'quit' to exit.{Style.RESET_ALL}")
            continue
        except EOFError:
            break


# ============================================================================
if __name__ == "__main__":
    main()
