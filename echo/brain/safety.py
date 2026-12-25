"""Pure command-safety and text-parsing logic for Echo's LLM brain.

SAFETY-CRITICAL: the functions here decide whether a physical movement command
(FORWARD / BACKWARD / LEFT / RIGHT / STOP) is emitted to the robot's motors.
A wrong decision moves real hardware, so this module is kept deliberately small,
deterministic, and — importantly — free of any heavy dependency (no torch, cv2,
mediapipe, or even colorama). It imports only the standard library, so the full
test suite and CI can exercise the real safety gate in seconds without a GPU.

The three defensive layers (see README / report.md):
  1. Structural  — parse the XML `<response>`/`<command>` and reject anything
                   that is not one of the six valid commands.
  2. Semantic    — a movement command is dropped to NONE unless the user's own
                   transcript actually contains a movement phrase. "Do not" in
                   front of a movement, or any word for stopping, means STOP.
  3. Override    — when the transcript is unambiguous, the user's words win over
                   whatever the LLM produced.
"""

import re

# ---------------------------------------------------------------------------
# Command vocabulary
# ---------------------------------------------------------------------------
VALID_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP", "NONE"}

# Stopping is safe, so a hint is enough. Moving is not, so it takes a clear order
# (see extract_direct_command).
STOP_WORDS = (r"(?:stop|halt|freeze|stay|wait|pause|brake|whoa|cease|terminate"
              r"|(?:stand|keep|be|hold) still|hold (?:on|it|position))")
STOP_REGEX = re.compile(rf"\b{STOP_WORDS}\b")
# Any form of these counts after a negation: "go", "going", "reversed".
MOVE_REGEX = re.compile(r"\b(?:go(?:es|ing)?\b|mov|driv|turn|rotat|spin|step|roll|back up"
                        r"|forward|backward|advanc|revers|retreat)")
NEGATION_REGEX = re.compile(r"\b(?:not|never|cannot|\w+n't"
                            r"|(?:do|did|does|ca|wo|would|could|should|must|is|are|was)nt)\b")
# The only negations that take back a stop. "It won't stop" is a cry for help, not one of them.
NEGATED_STOP_REGEX = re.compile(rf"\b(do not|don't|dont|never)\s+(?:ever\s+|just\s+)?{STOP_WORDS}\b"
                                r"|\b(can't|cant|cannot) wait\b")

# Template / placeholder text that must never be spoken aloud.
TEMPLATE_PATTERNS = [
    r"your (?:natural )?(?:spoken )?response here",
    r"always a complete sentence",
    r"YOUR_SPOKEN_REPLY",
    r"a natural,? complete spoken sentence",
    r"insert response", r"your reply here",
]
TEMPLATE_REGEX = re.compile("|".join(TEMPLATE_PATTERNS), re.IGNORECASE)

# Whisper hallucination patterns produced on blank / noisy audio.
WHISPER_HALLUCINATION_PATTERNS = {
    "blank audio", "silence", "you", "thank you",
    "thanks for watching", "music", "applause",
    "faint buzzing", "buzzing", "humming",
    "thank you for watching", "subscribe",
    "like and subscribe", "see you next time",
    "bye", "the end", "thanks",
}

# The full COCO class list YOLO can report — used to catch objects the LLM
# mentions that were never actually detected (hallucinated objects).
ALL_YOLO_OBJECTS = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush", "table", "phone", "sofa",
}


# ---------------------------------------------------------------------------
# Movement-intent detection (safety layers 2 & 3)
# ---------------------------------------------------------------------------
def contains_movement_intent(transcript: str) -> bool:
    """True if the transcript itself holds an order; 'going' is not 'go forward'."""
    return extract_direct_command(transcript) is not None


def extract_direct_command(transcript: str):
    """Phrase-based command extraction — the user's words are the final arbiter."""
    # Take out the negated stop word, but keep its "do not": it may also cover a movement.
    t = NEGATED_STOP_REGEX.sub(r"\1\2 ", transcript.lower().replace("\u2019", "'"))
    if STOP_REGEX.search(t):
        return "STOP"
    negation = NEGATION_REGEX.search(t)
    if negation and MOVE_REGEX.search(t, negation.end()):
        return "STOP"
    if "move forward" in t or "go forward" in t or re.search(r'\badvance\b', t):
        return "FORWARD"
    if "move back" in t or "go back" in t or re.search(r'\b(?:reverse|retreat)\b', t):
        return "BACKWARD"
    if "turn left" in t or "go left" in t or "move left" in t:
        return "LEFT"
    if "turn right" in t or "go right" in t or "move right" in t:
        return "RIGHT"
    if re.search(r'\bforward\b', t):
        return "FORWARD"
    if re.search(r'\bbackward\b', t):
        return "BACKWARD"
    return None


# ---------------------------------------------------------------------------
# Vision context helpers
# ---------------------------------------------------------------------------
def build_context_block(visual_context) -> str:
    """Render the detected-objects list into a strict prompt block for the LLM."""
    if not visual_context:
        return (
            "Detected objects: NONE (camera sees nothing)\n\n"
            "STRICT RULE: You CANNOT see anything. Do NOT mention any objects."
        )
    obj_counts = {}
    for obj in visual_context:
        name = obj.split("(")[0].strip().lower()
        obj_counts[name] = obj_counts.get(name, 0) + 1
    obj_lines = "\n".join(f"  {i+1}. {obj}" for i, obj in enumerate(visual_context))
    count_parts = [f"{c} {n}{'s' if c > 1 else ''}" for n, c in obj_counts.items()]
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


def validate_response_objects(response_text, visual_context):
    """Return (is_valid, hallucinated) — objects named but never actually detected."""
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
    response_lower = response_text.lower()
    hallucinated = []
    for obj in ALL_YOLO_OBJECTS:
        if obj in response_lower and obj not in context_names:
            if re.search(rf'\b{re.escape(obj)}\b', response_lower):
                hallucinated.append(obj)
    return len(hallucinated) == 0, hallucinated


# ---------------------------------------------------------------------------
# Speech-to-text noise / hallucination filtering
# ---------------------------------------------------------------------------
def has_transcript_artifact(transcript: str) -> bool:
    """True if the transcript contains bracketed Whisper artifacts, e.g. '[music]'."""
    return bool(re.search(r'[\[\(].*[\]\)]', transcript))


def is_stt_hallucination(transcript: str) -> bool:
    """True for blank/too-short/known-hallucination or repetitive Whisper output."""
    cleaned = re.sub(r'[_.]', ' ', transcript).strip().lower()
    if cleaned in WHISPER_HALLUCINATION_PATTERNS or len(cleaned) <= 2:
        return True
    words = cleaned.split()
    if len(words) >= 4:
        pattern = ' '.join(words[:2])
        if cleaned.count(pattern) >= 3:
            return True
    return False


# ---------------------------------------------------------------------------
# TTS text cleanup
# ---------------------------------------------------------------------------
def clean_speech_text(text: str) -> str:
    """Strip XML tags / labels / template text and return a clean spoken string."""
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
        if re.match(r'^(FORWARD|BACKWARD|LEFT|RIGHT|STOP|NONE|QUERY|COMMAND|GESTURE_COMMAND)$',
                    s, re.I):
            continue
        lines.append(s)

    result = re.sub(r'\s+', ' ', ' '.join(lines)).strip()
    if re.match(r'^\d+$', result):
        return ""
    if TEMPLATE_REGEX.search(result):
        return ""
    return result


# ---------------------------------------------------------------------------
# The command safety gate (all three layers)
# ---------------------------------------------------------------------------
def parse_llm_output(raw_output: str, transcript: str = "", visual_context=None):
    """Parse raw LLM XML into (intent, response_text, command) and apply the gate.

    Layer 1 (structural): extract <response>/<command>; unknown command -> NONE.
    Layer 2 (semantic):   drop any command to NONE if the transcript has no
                          movement phrase.
    Layer 3 (override):   if the transcript states a direct command, it wins.
    Also strips template text and reports (but does not silently drop) any
    hallucinated objects.
    """
    def extract_tag(text, tag):
        m = re.search(f'<{tag}>(.*?)</{tag}>', text, re.DOTALL | re.IGNORECASE)
        return m.group(1).strip() if m else None

    # Robust response extraction with fallback.
    response_text = extract_tag(raw_output, "response")
    if response_text is None:
        cleaned = re.sub(r'<command>.*?</command>', '', raw_output, flags=re.DOTALL)
        cleaned = re.sub(r'<[^>]+>', '', cleaned).strip()
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        if cleaned and len(cleaned) > 3:
            response_text = cleaned
        else:
            response_text = "I'm sorry, I couldn't process that properly."

    raw_command = extract_tag(raw_output, "command") or ""
    command = raw_command.strip().upper()
    if command not in VALID_COMMANDS:
        if command:
            print(f"[PARSE] Unknown command '{command}' -> NONE")
        command = "NONE"

    # Layer 2: no movement intent -> force NONE.
    if command != "NONE" and not contains_movement_intent(transcript):
        print(f"[SAFETY GATE] Command '{command}' blocked - no movement phrase in transcript.")
        command = "NONE"

    # Layer 3: user's words are the final arbiter.
    if contains_movement_intent(transcript):
        direct_cmd = extract_direct_command(transcript)
        if direct_cmd and direct_cmd != command:
            print(f"[CMD OVERRIDE] LLM='{command}' -> User='{direct_cmd}'")
            command = direct_cmd

    # Template text detection.
    if TEMPLATE_REGEX.search(response_text):
        print("[TEMPLATE] Template text detected, replacing")
        response_text = "I'm here to help. What would you like to know?"

    # Hallucination detection (reported, not silently altered).
    if visual_context is not None:
        is_valid, hallucinated = validate_response_objects(response_text, visual_context)
        if not is_valid:
            print(f"[HALLUCINATION] Response mentions objects not in context: {hallucinated}")

    intent = "COMMAND" if command != "NONE" else "QUERY"
    return intent, response_text, command
