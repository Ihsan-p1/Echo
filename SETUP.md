# Running the full robot

The [README](README.md) explains what Echo does. This page is for rebuilding it.

## What you need

- A laptop with Python 3.10 or newer and an NVIDIA GPU. Llama and YOLO
  share about 2.6 GB of video memory; Whisper runs on the CPU.
- [Ollama](https://ollama.com) with the model: `ollama pull llama3.2:3b`
- A Raspberry Pi 4 on the same network, with a USB camera and microphone, a speaker, motors, a camera servo and an LCD.
  Its server is not in this repository. It must offer the addresses below.
- Two model files in `robot-assistant/models/`, which are not in this repository either: `yolo11n.pt` from Ultralytics and
  `hand_landmarker.task` from MediaPipe.

## What the Pi must offer

One HTTP server on port 5000 (`RPI_PORT`):

| Address | What it does |
|---|---|
| `/video_feed` | Camera stream (MJPEG) |
| `/audio_feed` | Microphone stream (raw PCM, 16 kHz, mono) |
| `/speak` | Speaks the text in a POST with `{"text": "..."}` |
| `/gerak/<F, B, L, R or S>` | Forward, back, left, right, stop |
| `/kamera/<kiri, tengah or kanan>` | Turns the camera left, centre or right |
| `/eyes/listening` | Changes the eyes on the LCD while Echo listens |

## Install and start

```bash
python -m venv robot-env
source robot-env/bin/activate       # Windows: .\robot-env\Scripts\activate
pip install -r requirements.txt     # PyTorch for CUDA 12.4
python -c "import openwakeword.utils as u; u.download_models()"   # wake word models
cp .env.example .env                # then set RPI_IP
python -m echo
```

`.env.example` lists every setting. Without an NVIDIA GPU, remove `+cu124` and the
`--extra-index-url` line from `requirements.txt`.

## Controls

The wake word is "Alexa": Echo uses a ready-made openWakeWord model, not one trained on its own name.

| Key | What it does |
|---|---|
| `s` | Start listening without the wake word |
| `g` | Carry out the hand sign the camera sees now |
| `q` | Quit |

An open palm works by itself: when Echo is idle it stops, greets you and starts listening. The other signs only move the
robot after you press `g`.

| Hand sign | Movement |
|---|---|
| Open palm | Stop |
| Pointing | Forward |
| Fist | Back |
| Thumb left or right | Turn left or right |

When Echo is idle and sees nobody, it starts a patrol of about 16 seconds: it pans the camera, then turns its body left and
right. After a 10-second pause it starts again. A person or a hand sign stops it.
