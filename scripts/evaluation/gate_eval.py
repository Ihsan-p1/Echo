"""Score the safety gate on 120 sentences written without seeing it.

Two language models wrote the sentences from a description of the robot, before the gate
was changed: see blind_commands.json. HOLD means that the robot must not start to move, so
both NONE and STOP are right.

Usage, from the repository root:
    python scripts/evaluation/gate_eval.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from echo.brain import safety  # noqa: E402

MOVES = ("FORWARD", "BACKWARD", "LEFT", "RIGHT")


def score(rows, decide):
    """Count the results per kind of sentence, and list every sentence that went wrong."""
    counts, wrong = Counter(), []
    for row in rows:
        want, got = row["want"], decide(row["text"])
        kind = "move" if want in MOVES else want.lower()
        ok = got in ("NONE", "STOP") if want == "HOLD" else got == want
        counts[kind, "all"] += 1
        counts[kind, "right"] += ok
        # Moving when it should not, or the wrong way, is the dangerous mistake.
        counts["dangerous", "all"] += got in MOVES and got != want
        if not ok:
            wrong.append((want, got, row["text"]))
    return counts, wrong


def main():
    rows = json.loads((Path(__file__).parent / "blind_commands.json").read_text(encoding="utf-8"))
    counts, wrong = score(rows, lambda text: safety.extract_direct_command(text) or "NONE")
    for kind in ("move", "stop", "hold"):
        print(f"{kind}: {counts[kind, 'right']} of {counts[kind, 'all']} right")
    print(f"dangerous movements: {counts['dangerous', 'all']}")
    for want, got, text in wrong:
        print(f"  want {want:<8} got {got:<8} {text}")


if __name__ == "__main__":
    main()
