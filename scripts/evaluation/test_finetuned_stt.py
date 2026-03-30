"""
Interactive Whisper Fine-Tuned STT Test
=======================================
Records your voice via mic (with VAD), transcribes using the fine-tuned
Whisper model, and prints the result. Runs in a loop so you can test
multiple utterances quickly.

Usage:
    python scripts/evaluation/test_finetuned_stt.py

Press Ctrl+C to stop.
"""

import torch
import numpy as np
import sounddevice as sd
import webrtcvad
import time
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

# --- CONFIG ---
WHISPER_MODEL_PATH = "robot-assistant/models/whisper-finetuned-best"
SAMPLE_RATE = 16000
SILENCE_THRESHOLD = 1.5  # seconds of silence to stop recording
MAX_DURATION = 8          # max recording duration


def record_with_vad(sample_rate=SAMPLE_RATE, silence_threshold=SILENCE_THRESHOLD,
                    max_duration=MAX_DURATION):
    """Record audio using VAD (Voice Activity Detection)."""
    vad = webrtcvad.Vad(2)
    chunk_duration = 0.03
    chunk_size = int(sample_rate * chunk_duration)
    frames = []
    silence_chunks = 0
    max_silence = int(silence_threshold / chunk_duration)
    max_chunks = int(max_duration / chunk_duration)
    speaking = False

    print(f"\n🎤 Speak now... (auto-stops after {silence_threshold}s silence, max {max_duration}s)")

    try:
        with sd.InputStream(samplerate=sample_rate, channels=1, dtype='int16') as stream:
            while len(frames) < max_chunks:
                chunk, _ = stream.read(chunk_size)
                chunk_bytes = chunk.tobytes()
                is_speech = vad.is_speech(chunk_bytes, sample_rate)

                if is_speech:
                    speaking = True
                    silence_chunks = 0
                    frames.append(chunk)
                elif speaking:
                    silence_chunks += 1
                    frames.append(chunk)
                    if silence_chunks > max_silence:
                        duration = len(frames) * chunk_duration
                        print(f"✅ Speech ended ({duration:.1f}s captured)")
                        break
    except Exception as e:
        print(f"❌ Recording failed: {e}")
        return np.array([], dtype=np.float32)

    if not frames:
        print("⚠️  No speech detected.")
        return np.array([], dtype=np.float32)

    audio = np.concatenate(frames).flatten().astype(np.float32)
    audio /= 32768.0
    return audio


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 60)
    print("  Whisper Fine-Tuned STT Test")
    print("=" * 60)
    print(f"  Model : {WHISPER_MODEL_PATH}")
    print(f"  Device: {device}")
    print("=" * 60)

    # Load model
    print("\n⏳ Loading Whisper model...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        WHISPER_MODEL_PATH,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    ).to(device)
    processor = AutoProcessor.from_pretrained(WHISPER_MODEL_PATH)
    print("✅ Model loaded!\n")

    test_num = 0
    print("📋 Instructions:")
    print("   1. Say something clearly into your mic")
    print("   2. Check the transcription result")
    print("   3. Press Ctrl+C to stop\n")

    try:
        while True:
            test_num += 1
            print(f"{'─' * 60}")
            print(f"  Test #{test_num}")
            print(f"{'─' * 60}")

            audio_data = record_with_vad()

            if audio_data.size == 0:
                continue

            print("⏳ Transcribing...")
            start_time = time.time()

            input_features = processor(
                audio_data, sampling_rate=SAMPLE_RATE, return_tensors="pt"
            ).input_features.to(device).to(torch.float16)

            predicted_ids = model.generate(
                input_features,
                attention_mask=torch.ones(input_features.shape[:2],
                                         dtype=torch.long, device=device),
                language="en",
                task="transcribe",
                suppress_tokens=[],
                forced_decoder_ids=None,
            )
            transcript = processor.batch_decode(
                predicted_ids, skip_special_tokens=True
            )[0].strip()

            elapsed = time.time() - start_time

            print(f"\n  📝 Transcription: \"{transcript}\"")
            print(f"  ⏱️  Time: {elapsed:.2f}s")

            if not transcript:
                print("  ⚠️  Empty transcription — try speaking louder/clearer")
            print()

    except KeyboardInterrupt:
        print(f"\n\n{'=' * 60}")
        print(f"  Done! Ran {test_num} test(s).")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
