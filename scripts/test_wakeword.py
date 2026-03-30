"""
Standalone wake word test — monitors mic and prints ALL model scores
so we can see how close "Echo" gets to triggering the 'alexa' model.

Press Ctrl+C to stop.
"""
import numpy as np
import pyaudio
from openwakeword.model import Model as WakeWordModel

# Load the alexa model
oww = WakeWordModel(wakeword_models=["alexa"], inference_framework="onnx")

print("=" * 50)
print("Wake Word Test — say 'Alexa' or 'Echo'")
print("Watching scores... (Ctrl+C to stop)")
print("=" * 50)

pa = pyaudio.PyAudio()
mic = pa.open(rate=16000, channels=1, format=pyaudio.paInt16,
              input=True, frames_per_buffer=1280)

try:
    while True:
        chunk = np.frombuffer(mic.read(1280, exception_on_overflow=False), dtype=np.int16)
        preds = oww.predict(chunk)
        for model_name, score in preds.items():
            # Print any score above 0.05 so we can see partial matches
            if score > 0.05:
                bar = "█" * int(score * 50)
                status = " ✅ TRIGGERED!" if score > 0.5 else ""
                print(f"  [{model_name}] score: {score:.4f} {bar}{status}")
except KeyboardInterrupt:
    print("\nStopped.")
finally:
    mic.stop_stream()
    mic.close()
    pa.terminate()
