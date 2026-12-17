"""Three-task concurrent Waakhond engine: Patrol, Stationary Detection, and Analysis."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Literal
import numpy as np
from src.camera import BaseCamera
from src.config import WatchdogConfig
from src.detector import StationaryMotionDetector
from src.models import (
    DogState,
    IncidentRecord,
    MotionDetectionEvent,
    WatchdogStatus,
    new_id,
    utc_now,
)
from src.notifier import DiscordNotifier
from src.robot_adapter import BaseRobotAdapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage
from src.vlm_analyzer import VlmAnalyzer


@dataclass
class PendingIncident:
    """Queue item handed from the detection thread to the analysis worker thread."""

    frame: np.ndarray
    event: MotionDetectionEvent


@dataclass(frozen=True)
class PatrolLeg:
    """One segment of the predefined continuous patrol loop."""

    name: str
    action: Literal["forward", "backward"]


# 2-leg alternating patrol loop (walks forward 1 step, sits/watches, walks backward, repeats).
DEFAULT_PATROL_ROUTE: tuple[PatrolLeg, ...] = (
    PatrolLeg(name="Vooruit (1/2)", action="forward"),
    PatrolLeg(name="Achteruit (2/2)", action="backward"),
)


class WatchdogEngine:
    """Orchestrates the 3 concurrent Waakhond tasks with clean shutdown."""

    def __init__(
        self,
        config: WatchdogConfig,
        camera: BaseCamera,
        robot: BaseRobotAdapter,
        detector: StationaryMotionDetector,
        vlm_analyzer: VlmAnalyzer,
        notifier: DiscordNotifier,
        storage: IncidentStorage,
        state: SharedWatchdogState | None = None,
    ) -> None:
        self.config = config
        self.camera = camera
        self.robot = robot
        self.detector = detector
        self.vlm_analyzer = vlm_analyzer
        self.notifier = notifier
        self.storage = storage
        self.state = (
            state
            if state is not None
            else SharedWatchdogState(state_file=config.state_file)
        )

        self._incident_queue: queue.Queue[PendingIncident] = queue.Queue(maxsize=4)
        self._lifecycle_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._threads: list[threading.Thread] = []
        self._patrol_route: tuple[PatrolLeg, ...] = DEFAULT_PATROL_ROUTE
        self._waypoint_index = 0

    def start(self) -> None:
        """Launch the 3 concurrent worker threads (Patrol, Detection, Analysis)."""
        with self._lifecycle_lock:
            if self._threads:
                return
            self.state.set_robot_status("ready")
            self.state.set_vlm_status(f"ready ({self.config.vlm_model})")
            self._threads = [
                threading.Thread(
                    target=self.patrol_loop,
                    name="patrol-task",
                    daemon=True,
                ),
                threading.Thread(
                    target=self.detection_loop,
                    name="detection-task",
                    daemon=True,
                ),
                threading.Thread(
                    target=self.analysis_loop,
                    name="analysis-task",
                    daemon=True,
                ),
            ]
            for worker in self._threads:
                worker.start()

    def stop(self, join_timeout: float = 2.0) -> None:
        """Stop all 3 threads cleanly, halt the robot, and close resources."""
        self.state.request_stop()
        try:
            self.robot.stop()
        except Exception as error:
            print(f"[ENGINE] Robot stop warning during shutdown: {error}")

        with self._lifecycle_lock:
            workers = list(self._threads)
            self._threads.clear()

        deadline = time.monotonic() + join_timeout
        for worker in workers:
            remaining = max(0.05, deadline - time.monotonic())
            worker.join(timeout=remaining)
            if worker.is_alive():
                print(f"[ENGINE] Worker thread did not exit within timeout: {worker.name}")

        try:
            self.camera.close()
        except Exception as error:
            print(f"[ENGINE] Camera close warning during shutdown: {error}")

        try:
            self.robot.close()
        except Exception as error:
            print(f"[ENGINE] Robot close warning during shutdown: {error}")

    def get_latest_frame(self) -> np.ndarray | None:
        """Return a copy of the latest camera frame for the optional preview window."""
        with self._frame_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _set_latest_frame(self, frame: np.ndarray) -> None:
        """Store the newest frame safely for UI preview consumers."""
        with self._frame_lock:
            self._latest_frame = frame

    # def _perform_patrol_step(self) -> PatrolLeg:
    #     """Stand up, walk one leg of the forward/backward loop, then stop."""
    #     leg = self._patrol_route[self._waypoint_index]
    #     self.robot.stand()
    #     self.state.set_patrol_info("standing", f"{leg.name} — Lopen op route")

    #     step_s = min(self.config.patrol_step_seconds, 5.0)
    #     print(f"[PATROL] {leg.name} | Beweging: {leg.action} ({step_s:.1f}s)")
    #     if leg.action == "forward":
    #         status = self.robot.move_forward(step_s)
    #     else:
    #         status = self.robot.move_backward(step_s)

    #     self.state.set_robot_status(status.status)
    #     self.robot.stop()
    #     self._waypoint_index = (self._waypoint_index + 1) % len(self._patrol_route)
    #     return leg

    OBSTACLE_CM = 30      # closer than this = something in the way
    CLEAR_CM = 40         # room needed to turn; the sonar sees the floor at ~52 cm, so stay below
    NO_ECHO_CM = 500      # sonar returns e.g. 6142 or 6553 when it missed the echo
    STEP_SECONDS = 0.3    # short steps, so the distance is checked often
    TURN_SECONDS = 2.0    # the ESP32 rejects more than MAX_DURATION (2.0); turns ~22 degrees
    BACK_SECONDS = 2.0
    TURNS = 7             # ~150 degrees: fewer is not enough when it approaches at an angle

    _needs_stand = True   # stand up before the next movement
    _watched = False      # already sat and watched the current obstacle

    def _sit_and_watch(self, label: str) -> bool:
        """Sit, settle and run motion detection. False if it could not watch."""
        self._needs_stand = True
        sit_status = self.robot.sit()
        self.state.set_robot_status(sit_status.status)
        if sit_status.status != "acknowledged":
            print(f"[PATROL] Zit-commando mislukt: {sit_status.detail}")
            self.detector.reset()
            self.state.wait_or_stop(0.5)
            return False

        self.state.set_patrol_info("sitting", f"{label} — Zitten & rondkijken")
        self.state.set_dog_state(DogState.SETTLING)
        self.detector.reset()
        if self.state.wait_or_stop(self.config.settle_seconds):
            return False

        if self.state.get_dog_state() != DogState.ALERTING:
            self.state.set_dog_state(DogState.WATCHING)
            self._wait_watching_window()
        return True

    def _read_distance(self, samples: int = 1) -> float | None:
        """Closest of `samples` valid sonar readings, or None on a sensor error."""
        valid: list[float] = []
        for _ in range(samples + 2):
            self.state.wait_or_stop(0.1)  # polled faster, the sonar misses echoes
            distance = self.robot.read_distance_cm()
            if distance is None:
                return None
            if 0 < distance < self.NO_ECHO_CM:
                valid.append(distance)
            if len(valid) == samples:
                break
        return min(valid, default=self.NO_ECHO_CM)

    def _turn_away(self) -> WatchdogStatus:
        """Turn away, backing up when needed: the MechDog turns in a forward arc."""
        turns = backs = 0
        status = self.robot.stop()
        while turns < self.TURNS and not self.state.is_stopped():
            distance = self._read_distance(samples=3)
            if distance is None:
                return self.robot.stop()
            # It cannot see behind itself, so never back up more than twice in a row.
            if distance < self.CLEAR_CM and backs < 2:
                print(f"[PATROL] {distance:.0f} cm -> achteruit")
                backs += 1
                seconds = self.BACK_SECONDS
                status = self.robot.move_backward(seconds)
            else:
                print(f"[PATROL] {distance:.0f} cm -> draaien ({turns + 1}/{self.TURNS})")
                turns += 1
                backs = 0
                seconds = self.TURN_SECONDS
                status = self.robot.turn_right(seconds)
            if status.status != "acknowledged":
                return status
            # The ESP32 replies at the start of a movement, so wait until it is finished.
            self.state.wait_or_stop(seconds)
        return status

    def _run_patrol_cycle(self) -> None:
        """Walk until something is close, watch it, then turn away if still blocked."""
        if self.state.get_dog_state() == DogState.ALERTING:
            self.state.wait_or_stop(0.05)
            return

        if self.config.stationary_only:
            self._sit_and_watch("Vaste positie")
            return

        self.state.set_dog_state(DogState.PATROLLING)
        self.detector.reset()
        if self._needs_stand:
            self.robot.stand()
            self._needs_stand = False
            self.state.set_patrol_info("standing", "Lopen")

        distance = self._read_distance(3 if self._watched else 1)  # None = sensor error
        print(f"[PATROL] Afstand tot obstakel: {distance} cm")
        if self.state.is_stopped():
            return
        if distance is None:
            self.robot.stop()
            self.state.wait_or_stop(0.5)
            return

        if self._watched and distance < self.CLEAR_CM:
            status = self._turn_away()
            self._watched = False
        elif distance < self.OBSTACLE_CM:
            self.robot.stop()
            print(f"[PATROL] Iets op {distance:.0f} cm -> kijken")
            self._watched = self._sit_and_watch("Obstakel")
            return
        else:
            self._watched = False
            status = self.robot.move_forward(self.STEP_SECONDS)

        self.state.set_robot_status(status.status)
        if status.status != "acknowledged":
            self.robot.stop()
            self.state.wait_or_stop(0.5)

    def patrol_loop(self) -> None:
        """Task 1: walk forward, watch obstacles, turn around."""
        print("[PATROL] Patrol task started")
        while not self.state.is_stopped():
            try:
                self._run_patrol_cycle()
            except Exception as error:
                print(f"[PATROL] Onverwachte fout in patrouillelus: {error}")
                try:
                    self.robot.stop()
                except Exception as stop_error:
                    print(f"[PATROL] Stoppen mislukt: {stop_error}")
                self.state.wait_or_stop(0.2)
        print("[PATROL] Patrol task stopped")

    def _wait_watching_window(self) -> None:
        """Hold still in WATCHING for the configured window unless an alert or stop occurs."""
        deadline = time.monotonic() + self.config.watch_window_seconds
        while not self.state.is_stopped():
            if self.state.get_dog_state() != DogState.WATCHING:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            self.state.wait_or_stop(min(0.05, remaining))

    # def _run_patrol_cycle(self) -> None:
    #     """Execute one walk -> sit -> settle -> watch cycle."""
    #     if self.state.get_dog_state() == DogState.ALERTING:
    #         self.state.wait_or_stop(0.05)
    #         return

    #     active_label = "Vaste positie"
    #     if not self.config.stationary_only:
    #         self.state.set_dog_state(DogState.PATROLLING)
    #         self.detector.reset()
    #         completed_leg = self._perform_patrol_step()
    #         active_label = completed_leg.name
    #         if self.state.is_stopped():
    #             return

    #     # Sit down and pause briefly so camera shake settles before baseline capture.
    #     sit_status = self.robot.sit()
    #     self.state.set_robot_status(sit_status.status)
    #     if sit_status.status != "acknowledged":
    #         print(
    #             f"[PATROL] {active_label} | Zit-commando niet bevestigd "
    #             f"({sit_status.status}: {sit_status.detail}) -> wacht op herpoging"
    #         )
    #         self.state.set_patrol_info("standing", f"{active_label} — Zit-commando mislukt")
    #         self.detector.reset()
    #         self.state.wait_or_stop(0.5)
    #         return

    #     self.state.set_patrol_info("sitting", f"{active_label} — Zitten & rondkijken")
    #     self.state.set_dog_state(DogState.SETTLING)
    #     self.detector.reset()
    #     if self.state.wait_or_stop(self.config.settle_seconds):
    #         return

    #     if self.state.get_dog_state() == DogState.ALERTING:
    #         return

    #     print(
    #         f"[PATROL] {active_label} | Zittend in stilstand -> WATCHING "
    #         f"({self.config.watch_window_seconds:.1f}s)"
    #     )
    #     self.state.set_dog_state(DogState.WATCHING)
    #     self._wait_watching_window()

    # def patrol_loop(self) -> None:
    #     """Task 1: Walk predefined loop -> sit -> settle -> watch -> repeat continuously."""
    #     print("[PATROL] Patrol task started (predefined circular route)")
    #     while not self.state.is_stopped():
    #         try:
    #             self._run_patrol_cycle()
    #         except Exception as error:
    #             print(f"[PATROL] Onverwachte fout in patrouillelus: {error}")
    #             self.state.wait_or_stop(0.2)
    #     print("[PATROL] Patrol task stopped")

    def _enqueue_confirmed_incident(
        self,
        frame: np.ndarray,
        change_ratio: float,
        consecutive_hits: int,
    ) -> None:
        """Record a confirmed motion trigger and push it onto the analysis queue."""
        self.state.increment_confirmed_triggers()
        event = MotionDetectionEvent(
            change_ratio=change_ratio,
            consecutive_frames=consecutive_hits,
        )
        print(
            f"[DETECT] Verandering bevestigd! "
            f"({change_ratio * 100:.1f}% in {consecutive_hits} frames)"
        )
        try:
            self._incident_queue.put_nowait(
                PendingIncident(frame=frame.copy(), event=event)
            )
        except queue.Full:
            print("[DETECT] Incident queue full; skipping duplicate frame")
            self.state.set_dog_state(DogState.SETTLING)

    def _handle_camera_frame(self, frame: np.ndarray) -> None:
        """Process one captured frame, detecting motion strictly while WATCHING and sitting."""
        self._set_latest_frame(frame)

        # Critical anti-false-alarm rule: never detect motion unless sitting and WATCHING.
        if (
            self.state.get_dog_state() != DogState.WATCHING
            or self.state.get_robot_pose() != "sitting"
        ):
            self.detector.reset()
            self.state.record_motion_metric(0.0, skipped_while_moving=True)
            return

        result = self.detector.check_frame(frame)
        self.state.record_motion_metric(result.change_ratio, skipped_while_moving=False)

        if result.triggered and self.state.try_enter_alerting():
            self._enqueue_confirmed_incident(
                frame=frame,
                change_ratio=result.change_ratio,
                consecutive_hits=result.consecutive_hits,
            )

    def detection_loop(self) -> None:
        """Task 2: Read camera frames and detect motion ONLY while state is WATCHING."""
        print("[DETECT] Stationary detection task started")
        while not self.state.is_stopped():
            try:
                frame = self.camera.read_frame()
                self.state.set_camera_status(self.camera.status())
                if frame is None:
                    self.state.wait_or_stop(0.05)
                    continue

                self._handle_camera_frame(frame)
                self.state.wait_or_stop(0.03)
            except Exception as error:
                print(f"[DETECT] Onverwachte fout in detectielus: {error}")
                self.state.wait_or_stop(0.2)
        print("[DETECT] Stationary detection task stopped")

    def _observe_and_select_snapshot(
        self,
        fallback_frame: np.ndarray,
    ) -> np.ndarray | None:
        """Wait `capture_delay_seconds` if configured and return the freshest frame."""
        delay = self.config.capture_delay_seconds
        if delay > 0:
            print(
                f"[ALERT] Beweging gezien — wacht {delay:.1f}s voor een duidelijke snapshot..."
            )
            self.state.set_vlm_status(f"observing ({delay:.1f}s)")
            if self.state.wait_or_stop(delay):
                return None

        latest = self.get_latest_frame()
        return latest if latest is not None else fallback_frame

    def _analyze_and_store_incident(
        self,
        pending: PendingIncident,
        snapshot_frame: np.ndarray,
    ) -> IncidentRecord:
        """Run Gemma 4 VLM analysis, save JPEG + JSONL, and dispatch Discord alert."""
        started_at = time.monotonic()
        incident_id = new_id()
        timestamp = utc_now()

        self.state.set_vlm_status(f"analyzing ({self.config.vlm_model})")
        self.state.increment_vlm_calls()
        vlm_result = self.vlm_analyzer.analyze_frame(snapshot_frame, timestamp)
        self.state.set_vlm_status(
            "fallback" if vlm_result.used_fallback else f"ready ({self.config.vlm_model})"
        )

        snapshot_path = self.storage.save_snapshot(
            snapshot_frame,
            incident_id=incident_id,
            timestamp=timestamp,
        )
        latency_seconds = round(time.monotonic() - started_at, 3)

        draft_record = IncidentRecord(
            incident_id=incident_id,
            timestamp=timestamp,
            trigger_reason=pending.event.trigger_reason,
            change_ratio=pending.event.change_ratio,
            description_nl=vlm_result.observation.description_nl,
            risk_level=vlm_result.observation.risk_level,
            report_nl=vlm_result.report_nl,
            latency_seconds=latency_seconds,
            image_path=str(snapshot_path),
            discord_status="dry_run",
            vlm_used_fallback=vlm_result.used_fallback,
        )

        notify_result = self.notifier.send_alert(draft_record, snapshot_path)
        final_record = draft_record.model_copy(
            update={
                "discord_status": notify_result.status,
                "discord_detail": notify_result.detail,
            }
        )
        self.storage.save_incident(final_record)
        self.state.record_incident(final_record.incident_id)
        return final_record

    def _process_incident(self, pending: PendingIncident) -> None:
        """Handle one confirmed incident: stop, observe, alarm, VLM, Discord, cooldown."""
        self.robot.stop()
        snapshot_frame = self._observe_and_select_snapshot(pending.frame)
        if snapshot_frame is None:
            return

        alarm_activated = False
        try:
            if self.state.get_robot_pose() == "sitting":
                print("[ALERT] Alarm activeren en snapshot analyseren...")
                self.robot.activate_alarm()
                alarm_activated = True
            else:
                print(
                    "[ALERT] Alarm overgeslagen: robot is niet in zit-houding "
                    f"(pose={self.state.get_robot_pose()})"
                )

            final_record = self._analyze_and_store_incident(pending, snapshot_frame)
            print(
                f"[ALERT] {final_record.report_nl} "
                f"(latency: {final_record.latency_seconds:.2f}s)"
            )
            self.state.wait_or_stop(self.config.alert_cooldown_seconds)
        finally:
            if alarm_activated:
                try:
                    self.robot.clear_alarm()
                except Exception as error:
                    print(f"[ALERT] Kon alarm niet wissen: {error}")
            self.detector.reset()
            if not self.state.is_stopped():
                self.state.set_dog_state(DogState.SETTLING)

    def analysis_loop(self) -> None:
        """Task 3: Consume confirmed incidents from the queue and dispatch VLM + alerts."""
        print("[VLM] Analysis & alert worker started")
        while not self.state.is_stopped():
            try:
                pending = self._incident_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            try:
                self._process_incident(pending)
            except Exception as error:
                print(f"[ALERT] Onverwachte fout tijdens incidentverwerking: {error}")
                if not self.state.is_stopped():
                    self.state.set_dog_state(DogState.SETTLING)
            finally:
                self._incident_queue.task_done()

        print("[VLM] Analysis & alert worker stopped")
