"""CLI runner for the 3-task Waakhond Proof of Concept."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
import cv2
import numpy as np

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.camera import create_camera
from src.config import WatchdogConfig, load_config
from src.detector import StationaryMotionDetector, parse_roi
from src.engine import WatchdogEngine
from src.models import BoundingBox, BoxOverlayMode, DogState, RuntimeSnapshot
from src.notifier import DiscordNotifier
from src.robot_adapter import create_robot_adapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage, OperatorControlChannel
from src.vlm_analyzer import VlmAnalyzer

STATE_COLORS_BGR: dict[DogState, tuple[int, int, int]] = {
    DogState.PATROLLING: (210, 140, 40),
    DogState.SETTLING: (40, 180, 220),
    DogState.WATCHING: (70, 190, 70),
    DogState.ANALYZING: (190, 90, 180),
    DogState.ALERTING: (45, 55, 230),
    DogState.STOPPED: (120, 120, 120),
}

OVERLAY_COLORS_BGR: dict[BoxOverlayMode, tuple[int, int, int]] = {
    "none": (230, 200, 50),
    "preview": (230, 200, 50),
    "confirming": (0, 165, 255),
    "analyzing": (210, 100, 220),
    "alert": (45, 55, 230),
}


def _resolve_overlay_style(
    snapshot: RuntimeSnapshot,
    overlay_mode: BoxOverlayMode,
) -> tuple[tuple[int, int, int], str]:
    """Return BGR color and pill label for the active bounding-box overlay mode."""
    mode = overlay_mode
    if mode == "none":
        if snapshot.dog_state == DogState.ALERTING:
            mode = "alert"
        elif snapshot.dog_state == DogState.ANALYZING:
            mode = "analyzing"
        elif snapshot.dog_state == DogState.WATCHING and snapshot.consecutive_hits > 0:
            mode = "confirming"
        else:
            mode = "preview"

    color = OVERLAY_COLORS_BGR.get(mode, (230, 200, 50))
    if mode == "alert":
        risk = snapshot.active_incident_risk or snapshot.last_vlm_risk
        label = (
            f"ALERT [{risk.upper()}]"
            if risk
            else f"ALERT ({snapshot.last_change_ratio * 100:.1f}%)"
        )
    elif mode == "analyzing":
        label = f"AI Analyzing ({snapshot.last_change_ratio * 100:.1f}%)"
    elif mode == "confirming":
        label = f"Motion {snapshot.consecutive_hits}/{snapshot.confirm_frames_required}"
    else:
        label = "Tracking" if snapshot.dog_state == DogState.WATCHING else "Preview (no alert)"
    return color, label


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
        "--patrol",
        choices=["straight", "circle"],
        default=None,
        help="Patrol version: straight (walk, turn at a wall) or circle (walk in a circle).",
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
    if args.patrol is not None:
        overrides["patrol_mode"] = args.patrol
    if args.camera is not None:
        overrides["camera_source"] = args.camera
    if args.backend is not None:
        overrides["robot_backend"] = args.backend
    return overrides


def draw_hud_overlay(
    frame: np.ndarray,
    snapshot: RuntimeSnapshot,
    bounding_boxes: list[BoundingBox] | None = None,
    roi: tuple[float, float, float, float] | None = None,
    overlay_mode: BoxOverlayMode = "none",
) -> np.ndarray:
    """Draw status banner, ROI box, live motion boxes, hit gauge, and VLM verdict."""
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    badge_color = STATE_COLORS_BGR.get(snapshot.dog_state, (120, 120, 120))

    if roi is not None:
        rx1 = int(roi[0] * width)
        ry1 = int(roi[1] * height)
        rx2 = int(roi[2] * width)
        ry2 = int(roi[3] * height)
        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (220, 200, 60), 1)

    if bounding_boxes:
        box_color, label = _resolve_overlay_style(snapshot, overlay_mode)
        for box in bounding_boxes:
            cv2.rectangle(
                annotated,
                (box.x, box.y),
                (box.x + box.w, box.y + box.h),
                box_color,
                2,
            )

        primary = bounding_boxes[0]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        pill_w = text_w + 12
        pill_h = text_h + baseline + 8
        pill_x1 = max(0, min(max(0, width - pill_w), primary.x))
        pill_x2 = min(width, pill_x1 + pill_w)
        pill_y1 = max(74, primary.y - pill_h - 2)
        if pill_y1 + pill_h > height:
            pill_y1 = max(74, height - pill_h)
        pill_y2 = min(height, pill_y1 + pill_h)
        cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), box_color, -1)
        cv2.putText(
            annotated,
            label,
            (pill_x1 + 6, pill_y2 - baseline - 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    cv2.rectangle(annotated, (0, 0), (width, 72), (24, 24, 24), -1)
    cv2.rectangle(annotated, (12, 12), (210, 56), badge_color, -1)
    cv2.putText(
        annotated,
        snapshot.dog_state.value,
        (22, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
    )

    motion_pct = snapshot.last_change_ratio * 100.0
    thresh_pct = snapshot.motion_threshold * 100.0
    info_line_1 = (
        f"Route: {snapshot.patrol_waypoint} ({snapshot.robot_pose}) | "
        f"Motion: {motion_pct:.1f}%/{thresh_pct:.1f}% "
        f"(Hits {snapshot.consecutive_hits}/{snapshot.confirm_frames_required})"
    )
    info_line_2 = (
        f"Cam: {snapshot.camera_status} | VLM: {snapshot.vlm_status} | "
        f"Filtered: {snapshot.false_alarms_filtered} | Dedup: {snapshot.duplicates_suppressed} | Q = quit"
    )
    cv2.putText(
        annotated,
        info_line_1,
        (222, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (240, 240, 240),
        1,
    )
    cv2.putText(
        annotated,
        info_line_2,
        (222, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (190, 190, 190),
        1,
    )

    # Motion progress bar along bottom of top HUD
    bar_x1, bar_x2 = 222, max(230, width - 16)
    fill_ratio = min(1.0, snapshot.last_change_ratio / max(snapshot.motion_threshold * 2.0, 0.01))
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * fill_ratio)
    bar_color = (45, 55, 230) if snapshot.last_change_ratio >= snapshot.motion_threshold else (70, 190, 70)
    cv2.rectangle(annotated, (bar_x1, 60), (bar_x2, 66), (60, 60, 60), -1)
    cv2.rectangle(annotated, (bar_x1, 60), (fill_x, 66), bar_color, -1)

    if snapshot.last_vlm_summary:
        cv2.rectangle(annotated, (0, height - 34), (width, height), (20, 20, 20), -1)
        risk_tag = f"[{snapshot.last_vlm_risk.upper()}] " if snapshot.last_vlm_risk else ""
        verdict_text = f"AI: {risk_tag}{snapshot.last_vlm_summary}"[:110]
        cv2.putText(
            annotated,
            verdict_text,
            (12, height - 11),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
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
        min_contour_area_ratio=config.motion_min_contour_area_ratio,
        baseline_alpha=config.motion_baseline_alpha,
        stability_frames=config.motion_stability_frames,
        stability_threshold=config.motion_stability_threshold,
        max_lighting_jump=config.motion_max_lighting_jump,
        roi=parse_roi(config.motion_roi),
    )
    vlm_analyzer = VlmAnalyzer(
        model=config.vlm_model,
        host=config.ollama_host,
        timeout_seconds=config.vlm_timeout_seconds,
        keep_alive=config.vlm_keep_alive,
        send_baseline_image=config.vlm_send_baseline_image,
    )
    notifier = DiscordNotifier(webhook_url=config.discord_webhook_url)
    storage = IncidentStorage(
        incidents_file=config.incidents_file,
        snapshots_dir=config.snapshots_dir,
    )
    state = SharedWatchdogState(state_file=config.state_file)
    control_channel = OperatorControlChannel(control_file=config.control_file)
    return WatchdogEngine(
        config=config,
        camera=camera,
        robot=robot,
        detector=detector,
        vlm_analyzer=vlm_analyzer,
        notifier=notifier,
        storage=storage,
        state=state,
        control_channel=control_channel,
    )


def run_preview_loop(engine: WatchdogEngine, stop_file: Path | None = None) -> None:
    """Display the live OpenCV HUD until the user presses Q/Esc or shutdown is triggered."""
    window_name = "MechDog Waakhond - Live Preview"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        while not engine.state.is_stopped():
            if stop_file is not None and stop_file.exists():
                break
            frame = engine.get_latest_frame()
            if frame is not None:
                boxes, overlay_mode = engine.get_latest_overlay_state()
                annotated = draw_hud_overlay(
                    frame,
                    engine.state.snapshot(),
                    bounding_boxes=boxes,
                    roi=engine.detector.roi,
                    overlay_mode=overlay_mode,
                )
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
        f"stationary_only={config.stationary_only} | patrol={config.patrol_mode} | "
        f"discord={discord_mode}"
    )

    # The dashboard starts/stops this program through these two files.
    config.data_dir.mkdir(parents=True, exist_ok=True)
    config.stop_file.unlink(missing_ok=True)
    config.pid_file.write_text(str(os.getpid()), encoding="utf-8")

    engine = build_engine(config)
    engine.start()
    try:
        if args.preview:
            run_preview_loop(engine, config.stop_file)
        else:
            while not engine.state.wait_or_stop(0.25):
                if config.stop_file.exists():
                    break
    except KeyboardInterrupt:
        print("\n[WAAKHOND] Ctrl+C ontvangen, bezig met afsluiten...")
    finally:
        engine.stop(join_timeout=2.0)
        config.pid_file.unlink(missing_ok=True)
        config.stop_file.unlink(missing_ok=True)
        print("[WAAKHOND] Netjes afgesloten.")


if __name__ == "__main__":
    main()
