"""Configuration loader and typed settings for the Waakhond PoC."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from src.models import RiskLevel

WAAKHOND_DIR = Path(__file__).resolve().parent.parent


def default_data_dir() -> Path:
    """Return the default directory for Waakhond runtime data and snapshots."""
    return WAAKHOND_DIR / "data"


def _read_env(name: str) -> str | None:
    """Return a stripped environment variable value, or None if unset or blank."""
    raw = os.getenv(name)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _env_str(name: str, default: str) -> str:
    """Read a trimmed string environment variable with a safe fallback."""
    value = _read_env(name)
    return value if value is not None else default


def _env_int(name: str, default: int) -> int:
    """Read an integer environment variable with a safe fallback."""
    value = _read_env(name)
    return int(value) if value is not None else default


def _env_float(name: str, default: float) -> float:
    """Read a float environment variable with a safe fallback."""
    value = _read_env(name)
    return float(value) if value is not None else default


def _env_bool(name: str, default: bool) -> bool:
    """Read a boolean environment variable accepting true/1/yes/on."""
    value = _read_env(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


class WatchdogConfig(BaseModel):
    """Typed configuration for the Waakhond patrol, detection, VLM, and alerts."""

    # VLM settings
    vlm_model: str = "gemma4:e4b"
    ollama_host: str = "http://127.0.0.1:11434"
    vlm_timeout_seconds: float = Field(default=20.0, gt=0.0)
    vlm_keep_alive: str = "15m"
    vlm_warmup_on_start: bool = True
    vlm_send_baseline_image: bool = True

    # Robot / Mock settings
    robot_backend: str = "mock"
    robot_id: str = "01"
    amqp_url: str = "amqp://guest:guest@127.0.0.1:5672/%2F"
    robot_ip: str = "192.168.0.29"
    robot_udp_port: int = Field(default=5005, ge=1, le=65535)
    udp_timeout_seconds: float = Field(default=5.0, gt=0.0)
    status_timeout_seconds: float = Field(default=8.0, gt=0.0)
    command_max_age_seconds: int = Field(default=10, ge=1)
    mock_mode: str = "ok"
    mock_enable_beep: bool = True

    # Camera & Discord
    camera_source: str = "0"
    camera_rotate: Literal[0, 90, 180, 270] = 180  # only applied to http streams (the dog camera)
    discord_webhook_url: str = ""

    # Patrol & stationary detection tuning
    patrol_step_seconds: float = Field(default=1.5, ge=0.05)
    settle_seconds: float = Field(default=0.8, ge=0.0)
    watch_window_seconds: float = Field(default=5.0, ge=0.05)
    motion_area_threshold: float = Field(default=0.025, gt=0.0, le=1.0)
    motion_pixel_diff_threshold: int = Field(default=25, ge=1, le=255)
    motion_confirm_frames: int = Field(default=3, ge=1)
    motion_min_contour_area_ratio: float = Field(default=0.01, ge=0.0, le=1.0)
    motion_baseline_alpha: float = Field(default=0.02, ge=0.0, le=1.0)
    motion_stability_frames: int = Field(default=3, ge=1)
    motion_stability_threshold: float = Field(default=0.015, ge=0.0, le=1.0)
    motion_max_lighting_jump: float = Field(default=40.0, ge=1.0, le=255.0)
    motion_roi: str = ""
    obstacle_distance_cm: float = Field(default=30.0, ge=0.0)
    capture_delay_seconds: float = Field(default=2.0, ge=0.0)
    alert_cooldown_seconds: float = Field(default=15.0, ge=0.0)
    incident_dedup_window_seconds: float = Field(default=30.0, ge=0.0)
    alarm_min_risk: RiskLevel = "middel"
    discord_min_risk: RiskLevel = "middel"
    stationary_only: bool = False
    patrol_mode: str = "straight"  # straight | circle (circle is not built yet)
    annotate_snapshots: bool = True

    # Data paths
    data_dir: Path = Field(default_factory=default_data_dir)

    @property
    def incidents_file(self) -> Path:
        """JSONL file storing all confirmed security incidents."""
        return self.data_dir / "incidents.jsonl"

    @property
    def snapshots_dir(self) -> Path:
        """Directory storing JPEG snapshots captured during alerts."""
        return self.data_dir / "snapshots"

    @property
    def state_file(self) -> Path:
        """JSON file holding the latest live state for the Streamlit dashboard."""
        return self.data_dir / "state.json"

    @property
    def pid_file(self) -> Path:
        """Holds the process id of the running watchdog_app.py (written by the app)."""
        return self.data_dir / "watchdog.pid"

    @property
    def stop_file(self) -> Path:
        """Created by the dashboard to ask the running watchdog_app.py to shut down cleanly."""
        return self.data_dir / "stop.flag"

    @property
    def log_file(self) -> Path:
        """Console output of a watchdog_app.py that was started from the dashboard."""
        return self.data_dir / "watchdog.log"

    @property
    def control_file(self) -> Path:
        """JSON file used to pass operator commands from dashboard to engine."""
        return self.data_dir / "control.json"

    @property
    def command_queue(self) -> str:
        """AMQP queue name for outgoing Waakhond robot commands."""
        return f"waakhond.{self.robot_id}.commands"

    @property
    def status_queue(self) -> str:
        """AMQP queue name for incoming Waakhond robot status replies."""
        return f"waakhond.{self.robot_id}.status"


def load_config(
    env_path: Path | None = None,
    overrides: dict[str, object] | None = None,
) -> WatchdogConfig:
    """Load Waakhond settings from `.env`, environment variables, and optional overrides."""
    target_env = env_path if env_path is not None else (WAAKHOND_DIR / ".env")
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)

    values: dict[str, object] = {
        "vlm_model": _env_str("VLM_MODEL", "gemma4:e4b"),
        "ollama_host": _env_str("OLLAMA_HOST", "http://127.0.0.1:11434"),
        "vlm_timeout_seconds": _env_float("VLM_TIMEOUT_SECONDS", 20.0),
        "vlm_keep_alive": _env_str("VLM_KEEP_ALIVE", "15m"),
        "vlm_warmup_on_start": _env_bool("VLM_WARMUP_ON_START", True),
        "vlm_send_baseline_image": _env_bool("VLM_SEND_BASELINE_IMAGE", True),
        "robot_backend": _env_str("ROBOT_BACKEND", "mock").lower(),
        "robot_id": _env_str("ROBOT_ID", "01"),
        "amqp_url": _env_str("AMQP_URL", "amqp://guest:guest@127.0.0.1:5672/%2F"),
        "robot_ip": _env_str("ROBOT_IP", "192.168.0.29"),
        "robot_udp_port": _env_int("ROBOT_UDP_PORT", 5005),
        "udp_timeout_seconds": _env_float("UDP_TIMEOUT_SECONDS", 5.0),
        "status_timeout_seconds": _env_float("STATUS_TIMEOUT_SECONDS", 8.0),
        "command_max_age_seconds": _env_int("COMMAND_MAX_AGE_SECONDS", 10),
        "mock_mode": _env_str("MOCK_MODE", "ok").lower(),
        "mock_enable_beep": _env_bool("MOCK_ENABLE_BEEP", True),
        "camera_source": _env_str("CAMERA_SOURCE", "0"),
        "camera_rotate": _env_int("CAMERA_ROTATE", 180),
        "discord_webhook_url": _env_str("DISCORD_WEBHOOK_URL", ""),
        "patrol_step_seconds": _env_float("PATROL_STEP_SECONDS", 1.5),
        "settle_seconds": _env_float("SETTLE_SECONDS", 0.8),
        "watch_window_seconds": _env_float("WATCH_WINDOW_SECONDS", 5.0),
        "motion_area_threshold": _env_float("MOTION_AREA_THRESHOLD", 0.025),
        "motion_pixel_diff_threshold": _env_int("MOTION_PIXEL_DIFF_THRESHOLD", 25),
        "motion_confirm_frames": _env_int("MOTION_CONFIRM_FRAMES", 3),
        "motion_min_contour_area_ratio": _env_float("MOTION_MIN_CONTOUR_AREA_RATIO", 0.01),
        "motion_baseline_alpha": _env_float("MOTION_BASELINE_ALPHA", 0.02),
        "motion_stability_frames": _env_int("MOTION_STABILITY_FRAMES", 3),
        "motion_stability_threshold": _env_float("MOTION_STABILITY_THRESHOLD", 0.015),
        "motion_max_lighting_jump": _env_float("MOTION_MAX_LIGHTING_JUMP", 40.0),
        "motion_roi": _env_str("MOTION_ROI", ""),
        "obstacle_distance_cm": _env_float("OBSTACLE_DISTANCE_CM", 30.0),
        "capture_delay_seconds": _env_float("CAPTURE_DELAY_SECONDS", 2.0),
        "alert_cooldown_seconds": _env_float("ALERT_COOLDOWN_SECONDS", 15.0),
        "incident_dedup_window_seconds": _env_float("INCIDENT_DEDUP_WINDOW_SECONDS", 30.0),
        "alarm_min_risk": _env_str("ALARM_MIN_RISK", "middel").lower(),
        "discord_min_risk": _env_str("DISCORD_MIN_RISK", "middel").lower(),
        "stationary_only": _env_bool("STATIONARY_ONLY", False),
        "patrol_mode": _env_str("PATROL_MODE", "straight").lower(),
        "annotate_snapshots": _env_bool("ANNOTATE_SNAPSHOTS", True),
    }

    if overrides:
        for key, val in overrides.items():
            if val is not None:
                values[key] = val

    return WatchdogConfig.model_validate(values)
