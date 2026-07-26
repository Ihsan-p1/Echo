"""Backward-compatible launcher for Echo.

The implementation now lives in the ``echo`` package (see echo/robot.py). This
thin shim keeps the historical entrypoint working:

    python scripts/robot_control_v2.py

The preferred invocation is:

    python -m echo
"""

import os
import sys

# Make the project root importable when this file is run directly.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from echo.robot import EchoRobot  # noqa: E402


if __name__ == "__main__":
    EchoRobot().run()
