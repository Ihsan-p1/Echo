# Echo

[![CI](https://github.com/Ihsan-p1/Echo/actions/workflows/ci.yml/badge.svg)](https://github.com/Ihsan-p1/Echo/actions/workflows/ci.yml)

Echo is a small tracked robot you can talk to. It listens, looks around and answers out loud. The speech, vision and
language models run on a laptop, not in the cloud, while a Raspberry Pi 4 handles the camera, microphone, speaker and motors.
I don't have the robot anymore, so there is no video of it here.

**The language model never controls the motors directly**, because it sometimes orders a movement nobody asked for. Once,
someone said "I'm going to the camera" and the model ordered a right turn. Now every order is checked against what the
person said:

```text
the person says                the model orders   the motors get
"I'm going to the camera"      RIGHT              nothing
"what do you see"              FORWARD            nothing
"turn right"                   LEFT               RIGHT
"don't go forward"             FORWARD            STOP
```

The first line comes from the robot's log of March 2026, and the other three are test inputs. The last column is what
[`echo/brain/safety.py`](echo/brain/safety.py) returns for each of them.

```mermaid
flowchart LR
    V[Voice] --> W[Whisper<br/>speech to text]
    C[Camera] --> Y[YOLO11n<br/>objects in view]
    C --> H[MediaPipe<br/>hand signs]
    W --> L[Llama 3.2 3B<br/>answer and order]
    Y --> L
    L --> G{Does the order match<br/>what was said?}
    W --> G
    G --> S[Speaker]
    G --> M[Motors]
    H --> M
```

## An order passes three checks before the motors move

1. It has to be `FORWARD`, `BACKWARD`, `LEFT`, `RIGHT`, `STOP` or `NONE`. Anything else is ignored.
2. The person must have used a movement phrase, such as "go back" or "turn left". The word "going" doesn't count. A
   stop word like "freeze" or "wait", or a negation like "don't" in front of a movement, returns `STOP`.
3. If the person gave a clear command, the robot follows the person, even when the model ordered something else.

This part of the code only needs Python's standard library, so its 121 tests run in CI without a GPU or the robot.

## Where the phrase checks still miss

On a blind set of 120 sentences written by two language models that had not seen the gate
([`scripts/evaluation/gate_eval.py`](scripts/evaluation/gate_eval.py)):

| Sentence type | Right now | Before negation and stop words |
|---|---|---|
| Stop orders (24) | 14 / 24 | 5 / 24 |
| Sentences where it must not move (48) | 43 / 48 (5 unwanted moves) | 37 / 48 (11 unwanted moves) |
| Move orders (48) | 14 / 48 | 14 / 48 |

Missing a move order leaves the robot still, which is safe. Moving when it should stay still is not. Five sentences in
the set still slip past, such as "please avoid going backward" (moves back) and "I'm looking forward to dinner tonight"
(moves forward), because the rules match simple phrases rather than meaning.

The checks also don't apply to hand signs or to the idle patrol, where the robot turns left and right by itself. Those
send fixed commands and never go through the language model.

## I fine-tuned the model, then went back to the original

I trained Llama 3.2 3B on commands for this robot with LoRA. My version over-fitted to a small set of examples, and the
original was better at sticking to the XML format the robot expects, so that is the one Echo uses. I don't have
side-by-side scores for the two in this repository. The training script is
[`scripts/training/llm_finetune.py`](scripts/training/llm_finetune.py).

## Run it

You can run the 121 tests, the linter and the 120-sentence check on any computer with Python 3.10 or newer:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
pytest
ruff check echo tests
python scripts/evaluation/gate_eval.py
```

Running the whole robot takes a Raspberry Pi, motors, and a server on the Pi whose code isn't in this repository.
[SETUP.md](SETUP.md) covers the hardware, the settings, the controls and what that server has to do.

## Licence

[MIT](LICENSE).
