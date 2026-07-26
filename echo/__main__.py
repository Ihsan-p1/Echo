"""Entrypoint: `python -m echo` launches the Echo robot assistant."""

from echo.robot import EchoRobot


def main():
    robot = EchoRobot()
    robot.run()


if __name__ == "__main__":
    main()
