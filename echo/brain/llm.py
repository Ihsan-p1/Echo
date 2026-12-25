"""Ollama LLM client — builds the structured-intent prompt and queries the brain.

Kept separate from the pure safety gate (echo/brain/safety.py): this module does
network I/O, while safety.py stays dependency-free and unit-testable.
"""

import time

import requests
from colorama import Fore, Style

from echo import config
from echo.brain import safety


def _build_system_prompt(direct_command) -> str:
    if direct_command == "STOP":
        movement_note = "The user wants the robot to stop or stay. The <command> MUST be STOP."
    elif direct_command:
        movement_note = "The user explicitly requested a movement. A movement command MAY be appropriate."
    else:
        movement_note = "The user did NOT request any movement. The <command> MUST be NONE."
    return (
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


def query_brain(ollama_model, conv_history, visual_context, user_input, on_error=None):
    """Query the Ollama chat API and return the raw XML string, or None on failure.

    on_error: optional callable(str) used to speak an apology on network errors
              (kept as a callback so this module has no dependency on the robot).
    """
    try:
        print(f"{Fore.YELLOW}[BRAIN]{Style.RESET_ALL} Querying Ollama ({ollama_model})...")

        direct_command = safety.extract_direct_command(user_input)
        context_block = safety.build_context_block(visual_context)
        system_prompt = _build_system_prompt(direct_command)

        user_message = (
            f"{context_block}\n\n"
            f"User said: {user_input}\n\n"
            "Reply ONLY in the XML format shown above."
        )

        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(conv_history.get_messages())
        messages.append({"role": "user", "content": user_message})

        t_start = time.time()
        payload = {
            "model": ollama_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": 0.25,
                "top_p": 0.9,
                "num_predict": 120,
                "repeat_penalty": 1.15,
            },
        }
        r = requests.post(f"{config.OLLAMA_BASE_URL}/api/chat", json=payload, timeout=60)
        r.raise_for_status()
        result = r.json()
        t_elapsed = time.time() - t_start

        raw_output = result.get("message", {}).get("content", "").strip()
        eval_count = result.get("eval_count", "?")
        print(f"{Fore.GREEN}[BRAIN]{Style.RESET_ALL} Response ({eval_count} tokens, {t_elapsed:.1f}s)")

        return raw_output

    except requests.ConnectionError:
        print(f"{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} Lost connection to Ollama")
        if on_error:
            on_error("Sorry, I lost connection to my brain.")
        return None
    except requests.Timeout:
        print(f"{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} Ollama timed out")
        if on_error:
            on_error("Sorry, I took too long to think.")
        return None
    except Exception as e:
        print(f"{Fore.RED}[BRAIN ERROR]{Style.RESET_ALL} LLM inference failed: {e}")
        if on_error:
            on_error("Sorry, I could not process that.")
        return None
