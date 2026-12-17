"""Pydantic data contracts and state enum for the Waakhond PoC."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Generate a unique string identifier for commands and incidents."""
    return str(uuid4())


class DogState(str, Enum):
    """Lifecycle states of the Waakhond state machine."""

    PATROLLING = "PATROLLING"
    SETTLING = "SETTLING"
    WATCHING = "WATCHING"
    ANALYZING = "ANALYZING"
    ALERTING = "ALERTING"
    STOPPED = "STOPPED"


WatchdogAction = Literal[
    "forward",
    "backward",
    "turn_left",
    "turn_right",
    "stop",
    "sit",
    "stand",
    "alarm",
    "clear_alarm",
    "distance",
]

CommandReplyStatus = Literal["acknowledged", "unknown", "failed", "rejected"]
RiskLevel = Literal["laag", "middel", "hoog"]
DiscordDeliveryStatus = Literal["sent", "dry_run", "failed", "skipped"]
SceneCategory = Literal[
    "persoon",
    "voorwerp",
    "dier",
    "licht_of_schaduw",
    "lege_ruimte",
    "onduidelijk",
]
IncidentStatus = Literal["open", "acknowledged", "false_alarm", "resolved"]
BoxOverlayMode = Literal["none", "preview", "confirming", "analyzing", "alert"]
OperatorAction = Literal[
    "acknowledge",
    "mark_false_alarm",
    "resume_patrol",
    "clear_alarm",
]

RISK_RANK: dict[RiskLevel, int] = {
    "laag": 1,
    "middel": 2,
    "hoog": 3,
}

MOVEMENT_ACTIONS: frozenset[str] = frozenset(
    {"forward", "backward", "turn_left", "turn_right"}
)


class BoundingBox(BaseModel):
    """Axis-aligned pixel bounding box for a detected motion region."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(ge=1)
    h: int = Field(ge=1)


class OperatorCommand(BaseModel):
    """Operator instruction sent from the dashboard to the running engine."""

    command_id: str = Field(default_factory=new_id)
    action: OperatorAction
    incident_id: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class WatchdogCommand(BaseModel):
    """Command message sent to the local mock, AMQP bridge, or ESP32 UDP robot."""

    command_id: str = Field(default_factory=new_id)
    robot_id: str
    action: WatchdogAction
    duration_s: float | None = Field(default=None, ge=0.1, le=5.0)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_duration(self) -> WatchdogCommand:
        """Ensure movement actions carry a duration while instant commands do not."""
        if self.action in MOVEMENT_ACTIONS and self.duration_s is None:
            raise ValueError(f"Action '{self.action}' requires duration_s")
        if self.action not in MOVEMENT_ACTIONS and self.duration_s is not None:
            raise ValueError(f"Action '{self.action}' must not have duration_s")
        return self


class WatchdogStatus(BaseModel):
    """Status reply returned by the robot backend after executing a command."""

    command_id: str
    robot_id: str
    status: CommandReplyStatus
    detail: str = ""
    distance_cm: float | None = None
    created_at: datetime = Field(default_factory=utc_now)


class VlmObservation(BaseModel):
    """Structured privacy-safe Dutch observation returned by the VLM."""

    description_nl: str = Field(min_length=1)
    risk_level: RiskLevel
    is_relevant_incident: bool = True
    scene_category: SceneCategory = "onduidelijk"
    observed_objects: list[str] = Field(default_factory=list)
    change_summary_nl: str = ""


class MotionDetectionEvent(BaseModel):
    """Event emitted when stationary motion detection confirms a real change."""

    detected_at: datetime = Field(default_factory=utc_now)
    change_ratio: float = Field(ge=0.0, le=1.0)
    consecutive_frames: int = Field(ge=1)
    trigger_reason: str = "stationary_motion"
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    frame_sharpness: float = Field(default=0.0, ge=0.0)


class IncidentRecord(BaseModel):
    """Persistent record of an analyzed Waakhond incident and notification outcome."""

    incident_id: str = Field(default_factory=new_id)
    timestamp: datetime = Field(default_factory=utc_now)
    trigger_reason: str
    change_ratio: float = Field(ge=0.0, le=1.0)
    description_nl: str
    risk_level: RiskLevel
    report_nl: str
    latency_seconds: float = Field(ge=0.0)
    image_path: str
    discord_status: DiscordDeliveryStatus
    discord_detail: str = ""
    vlm_used_fallback: bool = False
    is_relevant_incident: bool = True
    scene_category: SceneCategory = "onduidelijk"
    observed_objects: list[str] = Field(default_factory=list)
    alarm_activated: bool = True
    status: IncidentStatus = "open"
    baseline_image_path: str | None = None
    escalated_from: RiskLevel | None = None
    suppressed_duplicates: int = Field(default=0, ge=0)
    bounding_boxes: list[BoundingBox] = Field(default_factory=list)
    annotated_image_path: str | None = None


class RuntimeSnapshot(BaseModel):
    """Live telemetry snapshot persisted to state.json for the Streamlit dashboard."""

    dog_state: DogState = DogState.STOPPED
    robot_pose: str = "standing"
    patrol_waypoint: str = "Start"
    camera_status: str = "initializing"
    robot_status: str = "initializing"
    vlm_status: str = "ready"
    vlm_calls: int = 0
    confirmed_triggers: int = 0
    motion_checks_skipped: int = 0
    false_alarms_filtered: int = 0
    duplicates_suppressed: int = 0
    consecutive_hits: int = 0
    confirm_frames_required: int = 3
    motion_threshold: float = 0.025
    alarm_active: bool = False
    last_vlm_summary: str = ""
    last_vlm_risk: RiskLevel | None = None
    active_incident_id: str | None = None
    active_incident_risk: RiskLevel | None = None
    awaiting_operator: bool = False
    last_change_ratio: float = 0.0
    last_distance_cm: float | None = None
    last_incident_id: str | None = None
    updated_at: datetime = Field(default_factory=utc_now)
