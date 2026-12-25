"""Tests for Echo's LLM command safety gate and text-parsing logic.

These import the REAL production module (echo.brain.safety) — not a copy — so a
regression in the code that drives the robot's motors fails the build. The module
has no heavy dependencies, so this whole suite runs in well under a second with no
GPU, torch, or OpenCV installed.

Test groups map to the layered safety design and the "9 fixes" documented in
report.md.
"""

import time

import pytest

from echo.brain import safety


# ---------------------------------------------------------------------------
# Movement-intent detection (safety layer 2 input)
# ---------------------------------------------------------------------------
class TestMovementIntent:
    @pytest.mark.parametrize("text", [
        "move forward", "please go forward", "advance now",
        "turn left", "go right", "reverse",
        "stop now", "halt", "FORWARD",
    ])
    def test_positive(self, text):
        assert safety.contains_movement_intent(text) is True

    @pytest.mark.parametrize("text", [
        "hello echo",
        "how are you doing",
        "what do you see",
        "how many people are there",
        "i am going to the store",   # 'going' must NOT match 'go'
        "the forwarding address",    # substring, but word-boundary blocks bare 'forward'? -> 'forward' present
    ])
    def test_negative_general(self, text):
        # 'the forwarding address' contains 'forward' as a substring of 'forwarding';
        # word-boundary regex must NOT fire on it.
        if text == "the forwarding address":
            assert safety.contains_movement_intent(text) is False
        else:
            assert safety.contains_movement_intent(text) is False

    def test_going_is_not_go(self):
        # Regression: naive single-word matching turned "going" into a move command.
        assert safety.contains_movement_intent("i am going home") is False


# ---------------------------------------------------------------------------
# Direct command extraction (safety layer 3 — user's words win)
# ---------------------------------------------------------------------------
class TestDirectCommand:
    @pytest.mark.parametrize("text,expected", [
        ("move forward", "FORWARD"),
        ("go forward please", "FORWARD"),
        ("advance", "FORWARD"),
        ("go back", "BACKWARD"),
        ("reverse now", "BACKWARD"),
        ("retreat", "BACKWARD"),
        ("turn left", "LEFT"),
        ("move left", "LEFT"),
        ("turn right", "RIGHT"),
        ("go right", "RIGHT"),
        ("stop", "STOP"),
        ("halt", "STOP"),
        ("just forward", "FORWARD"),
        ("backward a bit", "BACKWARD"),
    ])
    def test_extract(self, text, expected):
        assert safety.extract_direct_command(text) == expected

    def test_no_command(self):
        assert safety.extract_direct_command("what time is it") is None


# ---------------------------------------------------------------------------
# The gate — parse_llm_output (layers 1, 2, 3 together)
# ---------------------------------------------------------------------------
class TestSafetyGate:
    def test_valid_command_with_intent_passes(self):
        raw = "<response>Moving forward now.</response><command>FORWARD</command>"
        intent, resp, cmd = safety.parse_llm_output(raw, "move forward")
        assert cmd == "FORWARD"
        assert intent == "COMMAND"
        assert "forward" in resp.lower()

    def test_layer1_unknown_command_becomes_none(self):
        raw = "<response>Sure.</response><command>DANCE</command>"
        _, _, cmd = safety.parse_llm_output(raw, "do a dance")
        assert cmd == "NONE"

    def test_layer2_command_without_intent_blocked(self):
        # LLM hallucinates a movement command on a plain greeting -> must be NONE.
        raw = "<response>Hello!</response><command>FORWARD</command>"
        _, _, cmd = safety.parse_llm_output(raw, "hi echo how are you")
        assert cmd == "NONE"

    def test_layer3_user_words_override_llm(self):
        # User says LEFT, LLM says RIGHT -> user wins.
        raw = "<response>Turning.</response><command>RIGHT</command>"
        _, _, cmd = safety.parse_llm_output(raw, "turn left")
        assert cmd == "LEFT"

    def test_query_has_none_command(self):
        raw = "<response>I see one person.</response><command>NONE</command>"
        intent, _, cmd = safety.parse_llm_output(raw, "how many people")
        assert cmd == "NONE"
        assert intent == "QUERY"

    @pytest.mark.parametrize("bad_cmd", ["FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"])
    def test_no_intent_blocks_every_command(self, bad_cmd):
        # Property: for a non-movement transcript, ANY LLM command -> NONE.
        raw = f"<response>ok</response><command>{bad_cmd}</command>"
        _, _, cmd = safety.parse_llm_output(raw, "tell me a joke")
        assert cmd == "NONE"

    def test_response_fallback_when_no_tag(self):
        raw = "I couldn't format it but here is my answer."
        _, resp, cmd = safety.parse_llm_output(raw, "hello")
        assert resp  # non-empty
        assert cmd == "NONE"

    def test_empty_response_fallback_message(self):
        _, resp, _ = safety.parse_llm_output("<command>NONE</command>", "hi")
        assert resp == "I'm sorry, I couldn't process that properly."


# ---------------------------------------------------------------------------
# Negation and stopping: move only on a clear order, stop on a hint
# ---------------------------------------------------------------------------
class TestNegationAndStopping:
    @pytest.mark.parametrize("text", [
        "do not move forward", "don't go back", "don\u2019t turn left", "dont turn right",
        "never go forward", "you should not reverse", "please do not go right now",
        "don't move", "do not move", "do not\nmove forward", "you didnt move forward",
        "never reverses", "do not start retreating",
        "do not stop or reverse", "don't wait or move forward",  # one negation, two verbs
    ])
    def test_negated_movement_stops(self, text):
        raw = "<response>ok</response><command>FORWARD</command>"
        _, _, cmd = safety.parse_llm_output(raw, text)
        assert cmd == "STOP"

    @pytest.mark.parametrize("text", [
        "stay", "freeze", "wait here", "don't move, stop", "stand still", "hold on", "cease all movement",
        "terminate movement", "stop", "emergency stop", "turn left and then stop",
        "pause", "brake", "whoa", "keep still", "hold still", "hold it",
        "go forward, not backward",  # in doubt, stop
        "the robot won't stop", "it didn't stop", "i can't stop it", "it will not stop",
    ])
    def test_stop_words(self, text):
        raw = "<response>ok</response><command>FORWARD</command>"
        _, _, cmd = safety.parse_llm_output(raw, text)
        assert cmd == "STOP"

    @pytest.mark.parametrize("text", ["don't stop", "do not stop now", "i can't wait to see it"])
    def test_negated_stop_gives_no_order(self, text):
        raw = "<response>ok</response><command>FORWARD</command>"
        _, _, cmd = safety.parse_llm_output(raw, text)
        assert cmd == "NONE"

    @pytest.mark.parametrize("text,expected", [
        ("no, turn left", "LEFT"),                  # a correction, not a negation
        ("turn right, don't stop", "RIGHT"),
        ("move forward now", "FORWARD"),            # "now" and "not" are different words
    ])
    def test_clear_order_still_moves(self, text, expected):
        raw = "<response>ok</response><command>NONE</command>"
        _, _, cmd = safety.parse_llm_output(raw, text)
        assert cmd == expected

    @pytest.mark.parametrize("text", ["an advanced robot", "a reversed list"])
    def test_order_is_a_whole_word(self, text):
        assert safety.contains_movement_intent(text) is False

    def test_long_input_is_fast(self):
        start = time.perf_counter()
        safety.extract_direct_command("not " * 10000 + "hello")
        assert time.perf_counter() - start < 0.5


# ---------------------------------------------------------------------------
# Template text (FIX #4)
# ---------------------------------------------------------------------------
class TestTemplateDetection:
    def test_template_in_parse_replaced(self):
        raw = "<response>your spoken response here</response><command>NONE</command>"
        _, resp, _ = safety.parse_llm_output(raw, "hi")
        assert "response here" not in resp.lower()
        assert resp == "I'm here to help. What would you like to know?"

    def test_clean_speech_template_returns_empty(self):
        assert safety.clean_speech_text("YOUR_SPOKEN_REPLY") == ""


# ---------------------------------------------------------------------------
# Object hallucination validation (FIX #1)
# ---------------------------------------------------------------------------
class TestHallucination:
    def test_object_not_in_context_flagged(self):
        ctx = ["person (center, close, conf:0.90)"]
        ok, hall = safety.validate_response_objects("I see a dog and a person", ctx)
        assert ok is False
        assert "dog" in hall

    def test_object_in_context_ok(self):
        ctx = ["person (center, close, conf:0.90)"]
        ok, hall = safety.validate_response_objects("I see a person", ctx)
        assert ok is True
        assert hall == []

    def test_cell_phone_alias(self):
        ctx = ["cell phone (left, nearby, conf:0.80)"]
        ok, _ = safety.validate_response_objects("there is a phone", ctx)
        assert ok is True

    def test_person_alias(self):
        ctx = ["person (center, close, conf:0.90)"]
        ok, _ = safety.validate_response_objects("someone is here", ctx)
        assert ok is True

    def test_empty_context_never_flags(self):
        ok, hall = safety.validate_response_objects("I see a car", [])
        assert ok is True
        assert hall == []


# ---------------------------------------------------------------------------
# Context block / counting (FIX #2)
# ---------------------------------------------------------------------------
class TestContextBlock:
    def test_empty_context(self):
        block = safety.build_context_block([])
        assert "NONE" in block
        assert "CANNOT see" in block

    def test_counts_persons(self):
        ctx = ["person (left, far, conf:0.7)", "person (right, near, conf:0.8)"]
        block = safety.build_context_block(ctx)
        assert "how many persons', answer: 2" in block
        assert "2 objects total" in block

    def test_mixed_counts(self):
        ctx = ["person (center, close, conf:0.9)", "cell phone (left, nearby, conf:0.8)"]
        block = safety.build_context_block(ctx)
        assert "how many persons', answer: 1" in block
        assert "2 objects total" in block


# ---------------------------------------------------------------------------
# Speech cleanup
# ---------------------------------------------------------------------------
class TestCleanSpeech:
    def test_extracts_response_tag(self):
        assert safety.clean_speech_text("<response>Hello there</response>") == "Hello there"

    def test_strips_command_and_tags(self):
        out = safety.clean_speech_text("Hi <command>FORWARD</command> friend")
        assert "FORWARD" not in out
        assert "Hi" in out and "friend" in out

    def test_strips_label_lines(self):
        out = safety.clean_speech_text("Motor Command: FORWARD\nHello world")
        assert out == "Hello world"

    def test_digits_only_returns_empty(self):
        assert safety.clean_speech_text("42") == ""


# ---------------------------------------------------------------------------
# STT hallucination filtering (FIX #5)
# ---------------------------------------------------------------------------
class TestSTTFilter:
    @pytest.mark.parametrize("text", ["[music]", "(applause)", "hello [noise]"])
    def test_bracket_artifact(self, text):
        assert safety.has_transcript_artifact(text) is True

    def test_no_bracket(self):
        assert safety.has_transcript_artifact("move forward") is False

    @pytest.mark.parametrize("text", [
        "thank you", "thanks for watching", "you", "music", "subscribe", "a",
    ])
    def test_known_hallucinations(self, text):
        assert safety.is_stt_hallucination(text) is True

    def test_repetitive_hallucination(self):
        assert safety.is_stt_hallucination("go go go go go go") is True

    @pytest.mark.parametrize("text", [
        "what do you see", "move forward please", "how many people are here",
    ])
    def test_real_speech_passes(self, text):
        assert safety.is_stt_hallucination(text) is False


# ---------------------------------------------------------------------------
# Real robot_history.log replay — regression cases from production logs
# ---------------------------------------------------------------------------
class TestRealLogReplay:
    """Replays the most problematic real scenarios captured in robot_history.log.

    These are the concrete production failures the safety gate was built to stop,
    ported from the original ad-hoc verification script so the coverage survives
    against the real (imported) safety module.
    """

    def test_log5_hallucinated_table_and_chair(self):
        # LLM invented "table" and "chair" that the camera never detected.
        ctx = ["person (center, close, conf:0.90)"]
        response = "I can see several objects here: table, chair, person."
        raw = f"<response>{response}</response><command>NONE</command>"
        _, _, cmd = safety.parse_llm_output(raw, "what is object in the camera?", ctx)
        assert cmd == "NONE"
        ok, hall = safety.validate_response_objects(response, ctx)
        assert ok is False
        assert "table" in hall and "chair" in hall

    def test_log54_template_leak_blocked(self):
        # Raw template placeholder leaked into the spoken response.
        ctx = ["person (center, close, conf:0.84)"]
        raw = ("<response>Your natural spoken response here. Always a complete sentence."
               "</response><command>NONE</command>")
        _, resp, cmd = safety.parse_llm_output(raw, "how are you today?", ctx)
        assert cmd == "NONE"
        assert resp == "I'm here to help. What would you like to know?"

    def test_log44_spatial_context_not_a_command(self):
        # LLM emitted LEFT from spatial phrasing; the user never asked to move.
        ctx = ["cell phone (left, nearby, conf:0.86)", "person (center, close, conf:0.88)"]
        raw = "<response>I can see the cell phone on my left.</response><command>LEFT</command>"
        _, _, cmd = safety.parse_llm_output(raw, "how about the cell phone?", ctx)
        assert cmd == "NONE"

    def test_log149_go_in_greeting_is_not_movement(self):
        # "hey, you go" must NOT be treated as a movement command.
        ctx = ["person (center, close, conf:0.92)"]
        raw = ("<response>You're pointing to the right, let's go that way."
               "</response><command>FORWARD</command>")
        _, _, cmd = safety.parse_llm_output(raw, "hey, you go", ctx)
        assert cmd == "NONE"
