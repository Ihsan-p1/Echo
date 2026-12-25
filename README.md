# Echo: Context-Aware Interactive Robot Assistant

[![CI](https://github.com/Ihsan-p1/Echo/actions/workflows/ci.yml/badge.svg)](https://github.com/Ihsan-p1/Echo/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Echo is a context-aware interactive robot assistant built on a **hybrid laptop–RPi
architecture**: heavy AI inference runs on a CUDA-enabled laptop while a Raspberry Pi 4
handles real-time hardware control, camera streaming, and audio I/O over HTTP.

The system fuses **voice, vision, and gesture** into a single multimodal brain that
produces structured intent — and, critically, guards every physical motor command behind
a **three-layer safety gate** that is unit-tested in CI.

## System Architecture

```mermaid
flowchart LR
    subgraph RPi["Raspberry Pi 4 — Edge Controller (Flask HTTP API)"]
        CAM[USB Webcam] -->|MJPEG /video_feed| NET
        MIC[USB Mic] -->|PCM /audio_feed| NET
        NET((WiFi HTTP))
        NET -->|/gerak /kamera| MOT[Motors + Servo]
        NET -->|/speak| SPK[Bluetooth Speaker]
        NET -->|/eyes| EYE[LCD Eyes]
    end

    subgraph Laptop["Laptop — AI Server (CUDA)"]
        NET --> WAKE[Wake Word<br/>openwakeword]
        NET --> VIS[Vision<br/>YOLOv11n]
        NET --> GES[Gesture<br/>MediaPipe]
        NET --> STT[STT<br/>Whisper-medium/CPU]
        WAKE --> BRAIN
        VIS --> BRAIN
        GES --> BRAIN
        STT --> BRAIN
        BRAIN[LLM Brain<br/>Llama 3.2 3B via Ollama]
        BRAIN --> GATE{{"Safety Gate<br/>3 layers"}}
        GATE -->|validated command| NET
    end
```

### Laptop (AI Server) — NVIDIA GPU (CUDA)
- **Vision Engine**: YOLOv11n for real-time object detection with spatial context and distance estimation.
- **Gesture Engine**: MediaPipe HandLandmarker for deterministic gesture recognition (open palm, pointing, fist, thumbs).
- **STT (Speech-to-Text)**: Whisper-medium running on CPU to preserve GPU VRAM for the LLM.
- **Brain (LLM)**: Llama 3.2 3B Instruct served locally via **[Ollama](https://ollama.com)**, producing structured XML intent.
- **Wake Word**: `openwakeword` (ONNX) processing the remote audio stream for "Echo" detection.

### Raspberry Pi 4 (Edge Controller) — Flask HTTP API
| Endpoint | Purpose |
|----------|---------|
| `/video_feed` | MJPEG stream from USB webcam |
| `/audio_feed` | Raw PCM 16 kHz mono stream from USB mic |
| `/speak` | Text-to-speech via Bluetooth speaker |
| `/gerak/<cmd>` | Tank-track motor commands (F/B/L/R/S) |
| `/kamera/<dir>` | Camera pan servo (left/center/right) |
| `/eyes/<state>` | LCD eye state (idle/speaking/listening/sleep) |

> **A note on the LLM (engineering honesty).** The brain runs the **base** Llama 3.2 3B
> Instruct model through Ollama. A LoRA fine-tune was attempted (see
> `scripts/training/llm_finetune.py`) but **reverted** — the base instruct model produced
> more reliable structured XML than the fine-tune, which over-fit to the small
> instruction set. The fine-tuning tooling (`unsloth`) is therefore *not* a runtime
> dependency; it lives in `requirements-train.txt` for reproducibility only.

## Key Features

- **Multimodal Intent** — a unified LLM brain parses voice + gesture into structured XML
  `<response>`/`<command>`, gated by a 3-layer command validator.
- **Wake Word Activation** — background listening for "Echo" via `openwakeword`, streamed from the RPi mic.
- **Threaded Architecture** — separate threads for Vision, Wake Word, Audio Pipeline, and Sentinel Patrol for zero-lag processing.
- **Spatial Vision** — distance-aware detection (Red/Yellow/Green bboxes by proximity) with left/center/right positioning.
- **Servo Tracking** — automatic camera pan to follow a detected person via a wide dead-zone controller.
- **VAD Recording** — Voice Activity Detection (`webrtcvad`, aggressiveness 3) with silence cutoff and noise rejection.
- **Sentinel Patrol** — autonomous periodic scanning when idle, interrupted instantly on person/gesture detection.
- **Palm Greeting** — automatic greeting + mic activation on an open-palm gesture.
- **State HUD** — real-time on-screen status overlay (IDLE, LISTENING, THINKING, SPEAKING, PATROLLING).

## The Safety Gate (why the AI can't run the motors by accident)

`echo/brain/safety.py` is intentionally **dependency-free** (standard-library only — no
torch, cv2, or mediapipe) so the logic that drives physical motors can be exhaustively
unit-tested without a GPU. Every LLM output passes three layers before a motor moves:

1. **Structural** — parse the XML `<response>`/`<command>`; anything that is not one of the
   six valid commands becomes `NONE`.
2. **Semantic** — a movement command is dropped to `NONE` unless the user's own transcript
   actually contains a movement phrase (`"going"` never matches `"go"`). A hint is enough to
   stop: words such as `"freeze"` or `"wait"`, and `"do not"` in front of a movement, give `STOP`.
3. **Override** — when the transcript states a direct command, the user's words win over the LLM.

These layers, plus template/hallucination/STT-noise filtering, are covered by **121 tests**
that run in CI on every push to `main` and every pull request.

**How well it works.** On 120 sentences that two language models wrote without seeing the gate
(`python scripts/evaluation/gate_eval.py`), it understands 14 of 24 ways to say stop (5 before
negation and stop words were added) and 14 of 48 orders to move. Of the 48 sentences after which the robot
must not move, 5 still move it (11 before), for example "please avoid going backward". A missed order
to move is safe; a missed stop is not. One sentence is in both halves of the set. The sentences were
opened after the change was written; a code review then led to more fixes, which did not change these numbers.

## Project Structure

```
Echo/
├── echo/                       # Application package
│   ├── __main__.py             # Entrypoint: `python -m echo`
│   ├── config.py               # Environment-driven configuration (.env)
│   ├── robot.py                # EchoRobot orchestrator (threaded main loop)
│   ├── conversation.py         # Multi-turn conversation memory
│   ├── rpi_client.py           # HTTP client for the RPi (motors/servo/eyes/speaker)
│   ├── brain/
│   │   ├── safety.py           # ★ Dependency-free command safety gate + parsing
│   │   └── llm.py              # Ollama client + structured-intent prompting
│   ├── vision/gesture.py       # MediaPipe gesture recognition
│   ├── audio/                  # stream.py (remote PCM) + wakeword.py
│   └── capture/video.py        # Threaded MJPEG capture
├── tests/                      # pytest suite for the safety gate (no GPU needed)
├── scripts/
│   ├── robot_control_v2.py     # Backward-compatible launcher shim
│   ├── training/               # Fine-tuning scripts (YOLO, Whisper, LLM)
│   ├── evaluation/             # Model evaluation & testing
│   ├── setup/                  # Dataset download & environment setup
│   └── utils/                  # Data generation utilities
├── dashboard/                  # Web-based model performance dashboard
├── requirements.txt            # Runtime (inference) dependencies — pinned
├── requirements-train.txt      # Fine-tuning / dataset tooling
├── requirements-dev.txt        # Lint + test tooling (pytest, ruff)
└── pyproject.toml              # Project metadata + ruff/pytest config
```

## Installation

### Requirements
- Python 3.10+
- NVIDIA GPU with CUDA 12.4 support (6 GB+ VRAM recommended)
- [Ollama](https://ollama.com) running locally with the `llama3.2:3b` model (`ollama pull llama3.2:3b`)
- A Raspberry Pi 4 running the Flask HTTP API server
- Both devices on the same WiFi network

### Setup
```bash
python -m venv robot-env
# Windows: .\robot-env\Scripts\activate   |   Linux/macOS: source robot-env/bin/activate
pip install -r requirements.txt
```
> The runtime pins a CUDA 12.4 build of PyTorch (served from an extra index URL declared in
> `requirements.txt`). On a CPU-only machine, drop the `+cu124` local versions.

### Configuration
All deployment settings are read from a local `.env` file — **no source edits required**:
```bash
cp .env.example .env
```
Then edit `.env`:
```dotenv
RPI_IP=192.168.137.155        # your Raspberry Pi's IP on the WiFi network
OLLAMA_MODEL=llama3.2:3b
OLLAMA_BASE_URL=http://localhost:11434
```
See `.env.example` for the full list of overridable settings (model paths, thresholds, API keys).

### Launch
```bash
python -m echo
# or the legacy entrypoint:
python scripts/robot_control_v2.py
```

### Controls
| Key / Action | Effect |
|--------------|--------|
| Say **"Echo"** | Activate voice input |
| `s` | Force-open the microphone |
| `g` | Snapshot current hand gesture into the brain |
| `q` | Quit |

### Gesture Commands
| Gesture | Action |
|---------|--------|
| Open Palm | Stop + Auto-greet |
| Pointing | Move Forward |
| Fist | Move Backward |
| Thumb Left | Turn Left |
| Thumb Right | Turn Right |

## Testing

The safety gate is dependency-free, so the test suite runs in seconds **without** torch,
CUDA, or a Raspberry Pi:

```bash
pip install -r requirements-dev.txt
pytest          # 121 tests
ruff check echo tests
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same lint + test steps
on every push and pull request.

## Technical Notes
- **VRAM usage**: ~2.5 GB (LLM on GPU, Whisper on CPU to save VRAM).
- **STT**: Whisper-medium on CPU — higher accuracy than whisper-small, with VRAM freed for the LLM.
- **Network resilience**: all RPi HTTP calls use timeouts and automatic reconnection with graceful degradation.

## License
[MIT](LICENSE)
