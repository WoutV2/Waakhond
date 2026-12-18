"""Send one bark command to the mock or the real MechDog, without camera, VLM or engine."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

WAAKHOND_ROOT = Path(__file__).resolve().parent.parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.config import load_config
from src.robot_adapter import LocalMockRobotAdapter, create_robot_adapter


def main(argv: list[str] | None = None) -> int:
    """Send one bark, print the reply and duration; return 0 if it was acknowledged."""
    parser = argparse.ArgumentParser(description="Laat de Waakhond een keer blaffen.")
    parser.add_argument(
        "--backend",
        choices=["mock", "amqp", "udp"],
        default="mock",
        help="Robot backend (default: mock, ignores ROBOT_BACKEND from .env).",
    )
    args = parser.parse_args(argv)

    # The mock must be audible here, even if MOCK_ENABLE_BEEP is off.
    config = load_config(
        overrides={"robot_backend": args.backend, "mock_enable_beep": True}
    )
    robot = create_robot_adapter(config)
    try:
        started_at = time.monotonic()
        reply = robot.bark()
        elapsed = time.monotonic() - started_at
        print(f"[BARK-TEST] Antwoord: {reply.status} - {reply.detail}")
        print(f"[BARK-TEST] Antwoordtijd: {elapsed:.2f}s")
        if isinstance(robot, LocalMockRobotAdapter) and robot.bark_thread is not None:
            robot.bark_thread.join()
            print(f"[BARK-TEST] Geluid klaar na {time.monotonic() - started_at:.2f}s")
    finally:
        robot.close()
    return 0 if reply.status == "acknowledged" else 1


if __name__ == "__main__":
    raise SystemExit(main())
