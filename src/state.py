"""Thread-safe shared runtime state and shutdown coordination."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Literal
from src.models import DogState, RiskLevel, RuntimeSnapshot, utc_now

StatusFieldName = Literal["camera_status", "robot_status", "vlm_status"]


class SharedWatchdogState:
    """Coordinates state transitions, telemetry counters, and clean shutdown across threads."""

    def __init__(self, state_file: Path | None = None) -> None:
        self._lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._state_file = state_file
        self._snapshot = RuntimeSnapshot()

    def get_dog_state(self) -> DogState:
        """Return the current state machine value."""
        with self._lock:
            return self._snapshot.dog_state

    def get_robot_pose(self) -> str:
        """Return the current robot posture (`standing` or `sitting`)."""
        with self._lock:
            return self._snapshot.robot_pose

    def set_dog_state(self, new_state: DogState) -> None:
        """Update the dog state unless shutdown is active, and persist telemetry."""
        with self._lock:
            if self._stop_event.is_set() and new_state != DogState.STOPPED:
                return
            self._snapshot.dog_state = new_state
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def try_enter_analyzing(self) -> bool:
        """Atomically switch from WATCHING to ANALYZING only while the robot is sitting."""
        entered = False
        with self._lock:
            if (
                self._snapshot.dog_state == DogState.WATCHING
                and self._snapshot.robot_pose == "sitting"
                and not self._stop_event.is_set()
            ):
                self._snapshot.dog_state = DogState.ANALYZING
                self._snapshot.updated_at = utc_now()
                entered = True
        if entered:
            self.persist_state()
        return entered

    def promote_to_alerting(self) -> bool:
        """Atomically switch from ANALYZING (or WATCHING) to ALERTING while sitting."""
        entered = False
        with self._lock:
            if (
                self._snapshot.dog_state in (DogState.ANALYZING, DogState.WATCHING)
                and self._snapshot.robot_pose == "sitting"
                and not self._stop_event.is_set()
            ):
                self._snapshot.dog_state = DogState.ALERTING
                self._snapshot.updated_at = utc_now()
                entered = True
        if entered:
            self.persist_state()
        return entered

    def try_enter_alerting(self) -> bool:
        """Atomically switch from WATCHING to ALERTING only while the robot is sitting."""
        entered = False
        with self._lock:
            if (
                self._snapshot.dog_state == DogState.WATCHING
                and self._snapshot.robot_pose == "sitting"
                and not self._stop_event.is_set()
            ):
                self._snapshot.dog_state = DogState.ALERTING
                self._snapshot.updated_at = utc_now()
                entered = True
        if entered:
            self.persist_state()
        return entered

    def request_stop(self) -> None:
        """Signal all worker threads to exit and mark the dog state as STOPPED."""
        with self._lock:
            self._stop_event.set()
            self._snapshot.dog_state = DogState.STOPPED
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def is_stopped(self) -> bool:
        """Return True once shutdown has been requested."""
        return self._stop_event.is_set()

    def wait_or_stop(self, seconds: float) -> bool:
        """Sleep up to `seconds`, waking early if shutdown is requested. Returns True if stopped."""
        if seconds <= 0:
            return self._stop_event.is_set()
        return self._stop_event.wait(timeout=seconds)

    def _set_status_field(self, field_name: StatusFieldName, status: str) -> None:
        """Update one health status field on the snapshot and persist if changed."""
        changed = False
        with self._lock:
            if getattr(self._snapshot, field_name) != status:
                setattr(self._snapshot, field_name, status)
                self._snapshot.updated_at = utc_now()
                changed = True
        if changed:
            self.persist_state()

    def set_camera_status(self, status: str) -> None:
        """Update camera health status text and persist state if changed."""
        self._set_status_field("camera_status", status)

    def set_robot_status(self, status: str) -> None:
        """Update robot connection/health status text and persist state if changed."""
        self._set_status_field("robot_status", status)

    def set_vlm_status(self, status: str) -> None:
        """Update VLM health status text and persist state if changed."""
        self._set_status_field("vlm_status", status)

    def set_last_distance(self, distance_cm: float) -> None:
        """Store the latest ultrasonic obstacle distance reading in centimeters."""
        with self._lock:
            self._snapshot.last_distance_cm = round(distance_cm, 1)
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def set_patrol_info(self, pose: str, waypoint: str) -> None:
        """Update the dog's current pose (standing/sitting) and patrol waypoint label."""
        with self._lock:
            self._snapshot.robot_pose = pose
            self._snapshot.patrol_waypoint = waypoint
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def record_motion_metric(
        self,
        change_ratio: float,
        skipped_while_moving: bool = False,
        consecutive_hits: int = 0,
    ) -> None:
        """Update the latest observed motion ratio, hit streak, and skipped-frame counter."""
        with self._lock:
            self._snapshot.last_change_ratio = round(change_ratio, 4)
            self._snapshot.consecutive_hits = max(0, consecutive_hits)
            if skipped_while_moving:
                self._snapshot.motion_checks_skipped += 1
            self._snapshot.updated_at = utc_now()

    def set_detector_config(self, confirm_frames: int, area_threshold: float) -> None:
        """Store active detector threshold settings for dashboard/HUD display."""
        with self._lock:
            self._snapshot.confirm_frames_required = max(1, confirm_frames)
            self._snapshot.motion_threshold = area_threshold
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def increment_false_alarms_filtered(self) -> int:
        """Increment count of triggers dismissed by VLM as lighting/empty-room false alarms."""
        with self._lock:
            self._snapshot.false_alarms_filtered += 1
            self._snapshot.updated_at = utc_now()
            total = self._snapshot.false_alarms_filtered
        self.persist_state()
        return total

    def increment_duplicates_suppressed(self) -> int:
        """Increment count of repeat triggers suppressed during an ongoing incident."""
        with self._lock:
            self._snapshot.duplicates_suppressed += 1
            self._snapshot.updated_at = utc_now()
            total = self._snapshot.duplicates_suppressed
        self.persist_state()
        return total

    def set_alarm_active(self, active: bool) -> None:
        """Record whether the robot buzzer/light alarm is currently active."""
        changed = False
        with self._lock:
            if self._snapshot.alarm_active != active:
                self._snapshot.alarm_active = active
                self._snapshot.updated_at = utc_now()
                changed = True
        if changed:
            self.persist_state()

    def set_vlm_verdict(self, summary: str, risk: RiskLevel | None) -> None:
        """Store the latest VLM verdict summary and risk level for the HUD/dashboard."""
        with self._lock:
            self._snapshot.last_vlm_summary = summary
            self._snapshot.last_vlm_risk = risk
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def set_active_incident(
        self,
        incident_id: str | None,
        risk: RiskLevel | None,
        awaiting_operator: bool,
    ) -> None:
        """Update the active incident waiting on operator acknowledgment or cooldown."""
        with self._lock:
            self._snapshot.active_incident_id = incident_id
            self._snapshot.active_incident_risk = risk
            self._snapshot.awaiting_operator = awaiting_operator
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def increment_confirmed_triggers(self) -> int:
        """Increment confirmed stationary trigger count and return the new total."""
        with self._lock:
            self._snapshot.confirmed_triggers += 1
            self._snapshot.updated_at = utc_now()
            total = self._snapshot.confirmed_triggers
        self.persist_state()
        return total

    def increment_vlm_calls(self) -> int:
        """Increment VLM call counter and return the new total."""
        with self._lock:
            self._snapshot.vlm_calls += 1
            self._snapshot.updated_at = utc_now()
            total = self._snapshot.vlm_calls
        self.persist_state()
        return total

    def record_incident(self, incident_id: str) -> None:
        """Record the ID of the most recently completed incident."""
        with self._lock:
            self._snapshot.last_incident_id = incident_id
            self._snapshot.updated_at = utc_now()
        self.persist_state()

    def snapshot(self) -> RuntimeSnapshot:
        """Return a thread-safe copy of the current runtime telemetry."""
        with self._lock:
            return self._snapshot.model_copy()

    def persist_state(self) -> None:
        """Atomically write the current snapshot to `state.json` if configured."""
        if self._state_file is None:
            return
        with self._persist_lock:
            with self._lock:
                payload = self._snapshot.model_dump_json(indent=2)
            temp_file = self._state_file.with_suffix(".json.tmp")
            try:
                self._state_file.parent.mkdir(parents=True, exist_ok=True)
                temp_file.write_text(payload, encoding="utf-8")
                os.replace(temp_file, self._state_file)
            except PermissionError as error:
                # On Windows, an external reader (Streamlit) may briefly lock state.json.
                print(
                    f"[STATE] Transient file lock while updating "
                    f"{self._state_file.name}: {error}"
                )
            except OSError as error:
                print(f"[STATE] Failed to persist state to {self._state_file}: {error}")


def read_runtime_state(state_file: Path) -> RuntimeSnapshot | None:
    """Safely read `state.json` for external consumers such as the Streamlit dashboard."""
    if not state_file.exists():
        return None
    try:
        raw_text = state_file.read_text(encoding="utf-8")
        return RuntimeSnapshot.model_validate_json(raw_text)
    except (OSError, ValueError) as error:
        print(f"[STATE] Could not read runtime state from {state_file}: {error}")
        return None
