"""RemoteAudioStream — reads raw PCM audio from the RPi HTTP stream."""

import threading
import time

import numpy as np
import requests
from colorama import Fore, Style


class RemoteAudioStream:
    """
    Connects to an HTTP endpoint that streams raw PCM audio (16-bit, 16kHz, mono)
    and buffers it for consumption by wake word detection and VAD recording.

    Design follows ThreadedVideoCapture: a daemon thread reads continuously,
    and consumers call read() to pull audio chunks on demand.
    """

    def __init__(self, url, sample_rate=16000, reconnect_delay=2.0):
        self.url = url
        self.sample_rate = sample_rate
        self.reconnect_delay = reconnect_delay
        self._buffer = bytearray()
        self._lock = threading.Lock()
        self._running = True
        self._connected = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        # Wait for initial connection (up to 10s, matching video pattern)
        if not self._connected.wait(timeout=10):
            print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                  f"Warning: no audio connection in 10s — retrying in background")

    def _reader(self):
        """Background thread: continuously reads audio bytes from RPi HTTP stream."""
        while self._running:
            try:
                print(f"{Fore.YELLOW}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connecting to {self.url}...")
                resp = requests.get(self.url, stream=True, timeout=10)
                resp.raise_for_status()
                self._connected.set()
                print(f"{Fore.GREEN}[AUDIO STREAM]{Style.RESET_ALL} Connected.")

                # chunk_size=2560 = 1280 samples * 2 bytes = 80ms of audio
                for chunk in resp.iter_content(chunk_size=2560):
                    if not self._running:
                        break
                    if chunk:
                        with self._lock:
                            self._buffer.extend(chunk)
                            # Cap buffer at 5 seconds to prevent unbounded growth
                            max_bytes = self.sample_rate * 2 * 5
                            if len(self._buffer) > max_bytes:
                                self._buffer = self._buffer[-max_bytes:]

            except requests.exceptions.ConnectionError:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connection lost — retrying in {self.reconnect_delay}s")
            except requests.exceptions.Timeout:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Connection timeout — retrying in {self.reconnect_delay}s")
            except Exception as e:
                self._connected.clear()
                print(f"{Fore.RED}[AUDIO STREAM]{Style.RESET_ALL} "
                      f"Stream error: {e} — retrying in {self.reconnect_delay}s")

            if self._running:
                time.sleep(self.reconnect_delay)

    def read(self, num_samples):
        """
        Read exactly num_samples int16 samples from the buffer.
        Blocks until enough data is available or stream is stopped.
        Returns np.ndarray of dtype int16, or empty array if stopped.
        """
        num_bytes = num_samples * 2  # int16 = 2 bytes per sample
        while self._running:
            with self._lock:
                if len(self._buffer) >= num_bytes:
                    data = bytes(self._buffer[:num_bytes])
                    del self._buffer[:num_bytes]
                    return np.frombuffer(data, dtype=np.int16)
            time.sleep(0.005)  # 5ms poll
        return np.array([], dtype=np.int16)

    def flush(self):
        """Discard all buffered audio (call when switching from wake word to VAD)."""
        with self._lock:
            self._buffer.clear()

    def is_connected(self):
        return self._connected.is_set()

    def stop(self):
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=3)
