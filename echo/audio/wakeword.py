"""WakeWordListener — detects the "Echo" wake word on the remote audio stream."""

import threading
import time

from colorama import Fore, Style
from openwakeword.model import Model as WakeWordModel


class WakeWordListener:
    def __init__(self, audio_stream, sensitivity=0.3, debug=True):
        self.audio_stream = audio_stream
        self.oww = WakeWordModel(
            wakeword_models=["alexa"],
            inference_framework="onnx"
        )
        self.sensitivity  = sensitivity
        self.debug        = debug
        self._activated   = threading.Event()
        self._running     = False
        self._paused      = threading.Event()  # when SET, listener is paused
        self._thread      = None

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def pause(self):
        """Pause detection (e.g. while robot is speaking/listening)."""
        self._paused.set()
        self.oww.reset()  # clear any partial activations

    def resume(self):
        """Resume detection."""
        self.oww.reset()  # clear any buffered audio from paused period
        self._paused.clear()

    def _listen_loop(self):
        try:
            print(f"{Fore.YELLOW}[WAKE]{Style.RESET_ALL} Waiting for remote audio stream...")
            if not self.audio_stream.is_connected():
                self.audio_stream._connected.wait(timeout=30)
            print(f"{Fore.GREEN}[WAKE]{Style.RESET_ALL} Listener active — say 'Echo' to activate.")

            while self._running:
                try:
                    chunk = self.audio_stream.read(1280)
                    if chunk.size == 0:
                        break  # stream stopped
                    # Skip prediction while paused (robot is speaking/listening)
                    if self._paused.is_set():
                        continue
                    preds = self.oww.predict(chunk)
                    for _model_name, score in preds.items():
                        # Debug: show near-miss scores so user can calibrate
                        if self.debug and score > 0.1:
                            print(f"  [WAKE DEBUG] Echo: {score:.3f}"
                                  f" (threshold: {self.sensitivity})")
                        if score > self.sensitivity:
                            print(f"\n{Fore.GREEN}{Style.BRIGHT}[WAKE]{Style.RESET_ALL} "
                                  f"Echo detected! (score: {score:.2f})")
                            self._activated.set()
                            self.oww.reset()
                            time.sleep(0.3)
                except Exception as e:
                    print(f"{Fore.RED}[WAKE ERROR]{Style.RESET_ALL} Error reading audio: {e}")
                    time.sleep(1)
        except Exception as e:
            print(f"{Fore.RED}[WAKE ERROR]{Style.RESET_ALL} Could not start wake word listener: {e}")
        finally:
            print(f"{Fore.YELLOW}[WAKE]{Style.RESET_ALL} Listener thread stopped.")

    def check_activated(self):
        if self._activated.is_set():
            self._activated.clear()
            return True
        return False
