"""CLI runner for the 3-task Waakhond Proof of Concept."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import cv2
import numpy as np

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.camera import create_camera
from src.config import WatchdogConfig, load_config
from src.detector import StationaryMotionDetector
from src.engine import WatchdogEngine
from src.models import DogState, RuntimeSnapshot
from src.notifier import DiscordNotifier
from src.robot_adapter import create_robot_adapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage
from src.vlm_analyzer import VlmAnalyzer

STATE_COLORS_BGR: dict[DogState, tuple[int, int, int]] = {
    DogState.PATROLLING: (210, 140, 40),
    DogState.SETTLING: (40, 180, 220),
    DogState.WATCHING: (70, 190, 70),
    DogState.ALERTING: (45, 55, 230),
    DogState.STOPPED: (120, 120, 120),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the Waakhond runner."""
    parser = argparse.ArgumentParser(
        description="Opdracht 4 - De Waakhond (3 concurrent tasks + Gemma 4 VLM)"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Show a live OpenCV preview window with state & motion overlay (press 'q' to quit).",
    )
    parser.add_argument(
        "--stationary-only",
        action="store_true",
        help="Skip patrol steps and keep the camera stationary (SETTLING -> WATCHING).",
    )
    parser.add_argument(
        "--camera",
        type=str,
        default=None,
        help="Override CAMERA_SOURCE (e.g. 0, synthetic, or http://<esp32-ip>:81/stream).",
    )
    parser.add_argument(
        "--backend",
        choices=["mock", "amqp", "udp"],
        default=None,
        help="Override ROBOT_BACKEND (mock, amqp, or udp).",
    )
    return parser.parse_args(argv)


def build_cli_overrides(args: argparse.Namespace) -> dict[str, object]:
    """Translate parsed CLI flags into WatchdogConfig override entries."""
    overrides: dict[str, object] = {}
    if args.stationary_only:
        overrides["stationary_only"] = True
    if args.camera is not None:
        overrides["camera_source"] = args.camera
    if args.backend is not None:
        overrides["robot_backend"] = args.backend
    return overrides


def draw_hud_overlay(frame: np.ndarray, snapshot: RuntimeSnapshot) -> np.ndarray:
    """Draw a clean status banner, motion percentage, and health metrics on a frame."""
    annotated = frame.copy()
    badge_color = STATE_COLORS_BGR.get(snapshot.dog_state, (120, 120, 120))

    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 68), (24, 24, 24), -1)
    cv2.rectangle(annotated, (12, 12), (210, 54), badge_color, -1)
    cv2.putText(
        annotated,
        snapshot.dog_state.value,
        (22, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )

    motion_pct = snapshot.last_change_ratio * 100.0
    info_line_1 = (
        f"Route: {snapshot.patrol_waypoint} ({snapshot.robot_pose}) | "
        f"Motion: {motion_pct:.1f}%"
    )
    info_line_2 = (
        f"Cam: {snapshot.camera_status} | VLM calls: {snapshot.vlm_calls} | "
        f"Triggers: {snapshot.confirmed_triggers} | Q = quit"
    )
    cv2.putText(
        annotated,
        info_line_1,
        (225, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
    )
    cv2.putText(
        annotated,
        info_line_2,
        (225, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (190, 190, 190),
        1,
    )
    return annotated


def build_engine(config: WatchdogConfig) -> WatchdogEngine:
    """Assemble all Waakhond components from the active WatchdogConfig."""
    camera = create_camera(config)
    robot = create_robot_adapter(config)
    detector = StationaryMotionDetector(
        area_threshold=config.motion_area_threshold,
        pixel_diff_threshold=config.motion_pixel_diff_threshold,
        confirm_frames=config.motion_confirm_frames,
    )
    vlm_analyzer = VlmAnalyzer(
        model=config.vlm_model,
        host=config.ollama_host,
        timeout_seconds=config.vlm_timeout_seconds,
    )
    notifier = DiscordNotifier(webhook_url=config.discord_webhook_url)
    storage = IncidentStorage(
        incidents_file=config.incidents_file,
        snapshots_dir=config.snapshots_dir,
    )
    state = SharedWatchdogState(state_file=config.state_file)
    return WatchdogEngine(
        config=config,
        camera=camera,
        robot=robot,
        detector=detector,
        vlm_analyzer=vlm_analyzer,
        notifier=notifier,
        storage=storage,
        state=state,
    )


def run_preview_loop(engine: WatchdogEngine) -> None:
    """Display the live OpenCV HUD until the user presses Q/Esc or shutdown is triggered."""
    window_name = "MechDog Waakhond - Live Preview"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        while not engine.state.is_stopped():
            frame = engine.get_latest_frame()
            if frame is not None:
                annotated = draw_hud_overlay(frame, engine.state.snapshot())
                cv2.imshow(window_name, annotated)

            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> None:
    """Start the 3-task Waakhond engine and handle clean Ctrl+C shutdown."""
    args = parse_args(argv)
    config = load_config(overrides=build_cli_overrides(args))
    discord_mode = "enabled" if config.discord_webhook_url else "dry-run"
    print(
        f"[WAAKHOND] Starting | backend={config.robot_backend} | "
        f"camera={config.camera_source} | model={config.vlm_model} | "
        f"stationary_only={config.stationary_only} | discord={discord_mode}"
    )

    engine = build_engine(config)
    engine.start()
    try:
        if args.preview:
            run_preview_loop(engine)
        else:
            while not engine.state.wait_or_stop(0.25):
                pass
    except KeyboardInterrupt:
        print("\n[WAAKHOND] Ctrl+C ontvangen, bezig met afsluiten...")
    finally:
        engine.stop(join_timeout=2.0)
        print("[WAAKHOND] Netjes afgesloten.")


if __name__ == "__main__":
    main()
