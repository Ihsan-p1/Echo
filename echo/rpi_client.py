"""HTTP client for the Raspberry Pi robot API (motors, servo, eyes, speaker).

Motor / servo / eye calls are fire-and-forget (non-blocking): each spawns a
short-lived daemon thread so the vision/main loop is never stalled by network
latency to the Pi. `post_speak` is a blocking POST used by the TTS pipeline.
"""

import threading

import requests
from colorama import Fore, Style

from echo import config


def send_motor_command(command):
    """Send a movement command (FORWARD/BACKWARD/LEFT/RIGHT/STOP) to the RPi."""
    rpi_cmd = config.COMMAND_TO_RPI.get(command)
    if rpi_cmd is None:
        return

    def _send():
        try:
            url = f"{config.RPI_MOVE_URL}/{rpi_cmd}"
            resp = requests.get(url, timeout=config.RPI_HTTP_TIMEOUT)
            print(f"{Fore.MAGENTA}[MOTOR]{Style.RESET_ALL} >> {command} "
                  f"({rpi_cmd}) → HTTP {resp.status_code}")
        except requests.exceptions.Timeout:
            print(f"{Fore.RED}[MOTOR TIMEOUT]{Style.RESET_ALL} "
                  f"RPi unreachable for '{command}'")
        except requests.exceptions.ConnectionError:
            print(f"{Fore.RED}[MOTOR ERROR]{Style.RESET_ALL} "
                  f"Cannot connect to RPi at {config.RPI_BASE_URL}")
        except Exception as e:
            print(f"{Fore.RED}[MOTOR ERROR]{Style.RESET_ALL} {e}")

    threading.Thread(target=_send, daemon=True).start()


def send_servo_command(direction):
    """Send a servo pan command to the RPi (direction: left/center/right)."""
    servo_cmd = config.SERVO_COMMANDS.get(direction)
    if servo_cmd is None:
        return

    def _send():
        try:
            url = f"{config.RPI_SERVO_URL}/{servo_cmd}"
            resp = requests.get(url, timeout=config.RPI_HTTP_TIMEOUT)
            print(f"{Fore.CYAN}[SERVO]{Style.RESET_ALL} >> {direction} "
                  f"({servo_cmd}) → HTTP {resp.status_code}")
        except requests.exceptions.Timeout:
            print(f"{Fore.RED}[SERVO TIMEOUT]{Style.RESET_ALL} "
                  f"RPi unreachable for servo '{direction}'")
        except requests.exceptions.ConnectionError:
            print(f"{Fore.RED}[SERVO ERROR]{Style.RESET_ALL} "
                  f"Cannot connect to RPi at {config.RPI_BASE_URL}")
        except Exception as e:
            print(f"{Fore.RED}[SERVO ERROR]{Style.RESET_ALL} {e}")

    threading.Thread(target=_send, daemon=True).start()


def send_eye_state(state):
    """Set the RPi LCD eye state: idle, speaking, listening, sleep."""
    def _send():
        try:
            url = f"{config.RPI_EYES_URL}/{state}"
            requests.get(url, timeout=config.RPI_HTTP_TIMEOUT)
        except Exception:
            pass  # non-critical, don't spam logs
    threading.Thread(target=_send, daemon=True).start()


def post_speak(text, timeout=30):
    """Blocking POST to the RPi TTS endpoint. Returns the requests.Response."""
    return requests.post(config.RPI_SPEAK_URL, json={"text": text}, timeout=timeout)
