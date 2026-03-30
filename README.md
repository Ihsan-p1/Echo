# Echo: Context-Aware Interactive Robot Assistant

This repository contains the software stack for **Echo**, a context-aware interactive robot assistant. The system uses a hybrid laptop-RPi architecture: heavy AI inference runs on a CUDA-enabled laptop while a Raspberry Pi 4 handles real-time hardware control, camera streaming, and audio I/O over HTTP.

## Key Features

- **Wake Word Activation**: Background listening for "Echo" via `openwakeword`, streamed from RPi microphone.
- **Threaded Architecture**: Separate threads for Vision, Wake Word, Audio Pipeline, and Sentinel Patrol — ensuring zero-lag gesture/vision processing.
- **Remote Streaming**: MJPEG video and raw PCM audio streamed from RPi over HTTP with automatic reconnection.
- **Spatial Vision**: Distance-aware object detection (Red/Yellow/Green bboxes based on proximity) with 3D-like positioning (left/center/right).
- **Servo Tracking**: Automatic camera pan to follow detected persons using a wide dead-zone servo controller.
- **VAD Recording**: Voice Activity Detection (`webrtcvad`, aggressiveness 3) with automatic silence cutoff and noise rejection.
- **Multimodal Intent**: A unified LLM brain that parses voice + gesture input into structured XML `<response>` and `<command>`, with a 3-layer safety gate (structural validation, semantic keyword gate, direct keyword override).
- **Sentinel Patrol**: Autonomous periodic scanning (servo sweep + body turn) when idle, interrupted instantly upon person/gesture detection.
- **Palm Greeting**: Automatic greeting and mic activation when an open palm gesture is detected.
- **State HUD**: Real-time on-screen status overlay (IDLE, LISTENING, THINKING, SPEAKING, PATROLLING).

## System Architecture

The project is distributed across two primary hardware components communicating over WiFi HTTP:

### Laptop (AI Server)
NVIDIA GPU (CUDA) for heavy inference:
- **Vision Engine**: YOLOv11n for real-time object detection with spatial context and distance estimation.
- **Gesture Engine**: MediaPipe HandLandmarker for deterministic gesture recognition (open palm, pointing, fist, thumbs).
- **STT (Speech-to-Text)**: Whisper-medium running on CPU to preserve GPU VRAM for the LLM.
- **Brain (LLM)**: Llama 3.2 3B Instruct (4-bit quantized via `unsloth`) for structured intent parsing with XML output format.
- **Wake Word**: `openwakeword` (ONNX) processing remote audio stream for "Echo" detection.

### Raspberry Pi 4 (Edge Controller)
Acts as the hardware bridge and sensor hub, exposing a Flask HTTP API:
- **Video Stream**: MJPEG stream from USB webcam at `/video_feed`.
- **Audio Stream**: Raw PCM 16kHz mono stream from USB mic at `/audio_feed`.
- **TTS Output**: Text-to-speech via Bluetooth speaker at `/speak`.
- **Motor Control**: Tank-track motor commands (Forward/Backward/Left/Right/Stop) at `/gerak/<cmd>`.
- **Servo Control**: Camera pan servo (left/center/right) at `/kamera/<direction>`.
- **Eye Display**: LCD eye state control (idle/speaking/listening/sleep) at `/eyes/<state>`.

## Project Structure

```
Echo/
├── scripts/
│   ├── robot_control_v2.py      # Main orchestration script (all AI + control logic)
│   ├── test_camera.py           # Camera test utility
│   ├── test_wakeword.py         # Wake word detection test utility
│   ├── evaluation/              # Model evaluation & testing scripts
│   ├── training/                # Fine-tuning scripts (YOLO, Whisper, LLM)
│   ├── setup/                   # Dataset download & environment setup
│   └── utils/                   # Data generation & utility scripts
├── dashboard/                   # Web-based AI model performance dashboard
│   ├── index.html
│   ├── script.js
│   └── style.css
├── robot-assistant/             # Runtime data (gitignored)
│   ├── models/                  # Fine-tuned weights (YOLO, Whisper)
│   ├── voices/                  # TTS voice models
│   ├── data/                    # Training datasets
│   └── logs/                    # Runtime logs
└── README.md
```

## Installation & Usage

### Requirements
- Python 3.10+
- NVIDIA GPU with CUDA support (6GB+ VRAM recommended)
- Raspberry Pi 4 running the Flask HTTP API server
- Both devices on the same WiFi network

### Configuration
Update the RPi IP address in `scripts/robot_control_v2.py`:
```python
RPI_BASE_URL = "http://<your-rpi-ip>:5000"
```

### Launch
```powershell
# Activate environment and run
.\robot-env\Scripts\python.exe scripts/robot_control_v2.py
```

### Controls
- **Wake Word**: Say **"Echo"** to activate voice input.
- **Manual Trigger**: Press `s` to force open the microphone.
- **Gesture Mode**: Press `g` to snapshot current hand gesture into the brain.
- **Quit**: Press `q` to exit.

### Gesture Commands
| Gesture | Action |
|---------|--------|
| Open Palm | Stop + Auto-greet |
| Pointing | Move Forward |
| Fist | Move Backward |
| Thumb Left | Turn Left |
| Thumb Right | Turn Right |

## Technical Details

- **VRAM Usage**: ~2.5GB (LLM on GPU, Whisper on CPU to save VRAM).
- **STT**: Whisper-medium on CPU — higher accuracy than whisper-small, with VRAM freed for the LLM.
- **LLM Safety**: 3-layer command validation — structural XML parsing, semantic keyword gate, and direct keyword override ensure the robot never executes unintended movement commands.
- **Network Resilience**: All RPi HTTP calls use timeouts and automatic reconnection with graceful degradation.
