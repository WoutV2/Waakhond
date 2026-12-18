"""Three-task concurrent Waakhond engine: Patrol, Stationary Detection, and Analysis."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field
import numpy as np
from src.camera import BaseCamera
from src.config import WatchdogConfig
from src.detector import StationaryMotionDetector
from src.models import (
    RISK_RANK,
    BoundingBox,
    DogState,
    IncidentRecord,
    MotionDetectionEvent,
    new_id,
    utc_now,
)
from src.notifier import DiscordNotifier, NotificationResult
from src.robot_adapter import BaseRobotAdapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage, take_operator_command
from src.vlm_analyzer import VlmAnalyzer, format_dutch_report


@dataclass
class PendingIncident:
    """Queue item handed from the detection thread to the analysis worker thread."""

    frame: np.ndarray
    event: MotionDetectionEvent
    detected_monotonic: float = field(default_factory=time.monotonic)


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
        self._latest_boxes: list[BoundingBox] = []
        self._threads: list[threading.Thread] = []

    def _warmup_vlm(self) -> None:
        """Warm up the Ollama model in the background so the first trigger is fast."""
        self.state.set_vlm_status(f"warming up ({self.config.vlm_model})")
        ok, status_label = self.vlm_analyzer.warmup()
        if not self.state.is_stopped():
            self.state.set_vlm_status(status_label)
            if ok:
                print(f"[VLM] Model voorverwarmd: {status_label}")

    def start(self) -> None:
        """Launch the 3 concurrent worker threads (Patrol, Detection, Analysis)."""
        with self._lifecycle_lock:
            if self._threads:
                return
            self.state.set_robot_status("ready")
            self.state.set_vlm_status(f"ready ({self.config.vlm_model})")
            self.state.set_detector_config(
                self.detector.confirm_frames,
                self.detector.area_threshold,
            )
            self.config.control_file.unlink(missing_ok=True)  # drop old button presses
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
                threading.Thread(
                    target=self.operator_loop,
                    name="operator-task",
                    daemon=True,
                ),
            ]
            if self.config.vlm_warmup_on_start:
                self._threads.append(
                    threading.Thread(
                        target=self._warmup_vlm,
                        name="vlm-warmup",
                        daemon=True,
                    )
                )
            for worker in self._threads:
                worker.start()

    def stop(self, join_timeout: float = 2.0) -> None:
        """Stop all worker threads cleanly, halt the robot, and close resources."""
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

    def get_latest_bounding_boxes(self) -> list[BoundingBox]:
        """Return the latest live motion bounding boxes for the OpenCV preview HUD."""
        with self._frame_lock:
            return list(self._latest_boxes)

    def _set_latest_frame(
        self,
        frame: np.ndarray,
        boxes: list[BoundingBox] | None = None,
    ) -> None:
        """Store the newest frame and optional bounding boxes."""
        with self._frame_lock:
            self._latest_frame = frame
            if boxes is not None:
                self._latest_boxes = list(boxes)

#-----------------------------patrol settings-----------------------------

    OBSTACLE_CM = 30      # closer than this = something in the way
    CLEAR_CM = 40         # room needed to turn; the sonar sees the floor at ~52 cm, so stay below
    NO_ECHO_CM = 500      # sonar returns e.g. 6142 or 6553 when it missed the echo
    STEP_SECONDS = 0.3    # short steps, so the distance is checked often
    TURN_SECONDS = 2.0    # the ESP32 rejects more than MAX_DURATION (2.0)
    BACK_SECONDS = 2.0
    TURNS = 4             # ~180 degrees: TURN_RIGHT (50, -50) measured ~45 degrees per 2 s on the real dog

    STOP_SECONDS = 0.5  # wait after a stop command to let the robot settle before moving again
    _straight_line_stop = 0
    STRAIGHT_STEPS_UNTIL_PAUSE = 30  # after this many straight steps, pause to sit and watch

    CIRCLE_STRAIGHT_STEPS = 0     # straight steps between two arcs; 0 = tightest circle
    CIRCLE_STRAIGHT_SECONDS = 1.0  # length of one straight step (max 2.0)
    CIRCLE_TURNS_PER_LAP = 8      # 8 x TURN_SECONDS (2 s, ~45 deg) = ~360 deg; 0 = never pause

    _circle_phase = 0             # straight steps done since the last arc
    _lap_turns = 0       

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

        if self.state.get_dog_state() not in (DogState.ANALYZING, DogState.ALERTING):
            # Flush stale buffered camera frames before arming the stationary detector.
            self.camera.flush_buffer()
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

    def _circle_step(self) -> WatchdogStatus:
        """One step of the circle. Returns None when a lap is finished (time to watch)."""
        if self.CIRCLE_TURNS_PER_LAP and self._lap_turns >= self.CIRCLE_TURNS_PER_LAP:
            self._lap_turns = 0
            self._circle_phase = 0
            return None

        if self._circle_phase < self.CIRCLE_STRAIGHT_STEPS:
            self._circle_phase += 1
            seconds = self.CIRCLE_STRAIGHT_SECONDS
            status = self.robot.move_forward(seconds)
            self._sit_and_watch("pauze in patrouille") #hier stonden seconden 
        else:
            self._circle_phase = 0
            self._lap_turns += 1
            seconds = self.TURN_SECONDS
            status = self.robot.turn_right(seconds)

        # The ESP32 replies at the start of a movement, so wait until it is finished,
        # otherwise the next command cuts this one short.
        if status.status == "acknowledged":
            self.state.wait_or_stop(self.STEP_SECONDS)
        return status

    def _run_patrol_cycle(self) -> None:
        """Walk until something is close, watch it, then turn away if still blocked."""
        if self.state.get_dog_state() in (DogState.ANALYZING, DogState.ALERTING):
            self.state.wait_or_stop(self.STOP_SECONDS)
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
            if self.config.patrol_mode == "circle":
                status = self._circle_step()
                if status is None:  # lap finished: sit and watch once
                    print("[PATROL] Ronde klaar -> kijken")
                    self._sit_and_watch("Ronde klaar")
                    return
            else:
                status = self.robot.move_forward(self.STEP_SECONDS)
                if self._straight_line_stop > self.STRAIGHT_STEPS_UNTIL_PAUSE: 
                    self._sit_and_watch("pauze in patrouille")
                    self._straight_line_stop = 0
                else:
                    self._straight_line_stop += 1

        self.state.set_robot_status(status.status)
        if status.status != "acknowledged":
            self.robot.stop()
            self.state.wait_or_stop(self.STOP_SECONDS)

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

    def _enqueue_confirmed_incident(
        self,
        frame: np.ndarray,
        change_ratio: float,
        consecutive_hits: int,
        bounding_boxes: list[BoundingBox] | None = None,
    ) -> None:
        """Record a confirmed motion trigger and push it onto the analysis queue."""
        self.state.increment_confirmed_triggers()
        boxes = list(bounding_boxes) if bounding_boxes else []
        event = MotionDetectionEvent(
            change_ratio=change_ratio,
            consecutive_frames=consecutive_hits,
            bounding_boxes=boxes,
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
        """Process one captured frame; detect motion ONLY while sitting and WATCHING."""
        dog_state = self.state.get_dog_state()
        robot_pose = self.state.get_robot_pose()

        if dog_state == DogState.WATCHING and robot_pose == "sitting":
            result = self.detector.check_frame(frame)
            self._set_latest_frame(frame, boxes=result.bounding_boxes)
            self.state.record_motion_metric(
                result.change_ratio,
                skipped_while_moving=False,
                consecutive_hits=result.consecutive_hits,
            )

            if result.triggered and self.state.try_enter_analyzing():
                self._enqueue_confirmed_incident(
                    frame=frame,
                    change_ratio=result.change_ratio,
                    consecutive_hits=result.consecutive_hits,
                    bounding_boxes=result.bounding_boxes,
                )
            return

        if dog_state not in (DogState.ANALYZING, DogState.ALERTING):
            # Critical anti-false-alarm rule: never trigger alerts unless sitting and WATCHING.
            self.detector.reset()
            self.state.record_motion_metric(0.0, skipped_while_moving=True, consecutive_hits=0)
        self._set_latest_frame(frame, boxes=[])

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

    def _capture_snapshot_after_delay(self, pending: PendingIncident) -> np.ndarray | None:
        """Wait `capture_delay_seconds` and return the freshest available frame."""
        delay = self.config.capture_delay_seconds
        if delay > 0:
            print(
                f"[ALERT] Beweging gezien — wacht {delay:.1f}s en neem snapshot voor VLM..."
            )
            self.state.set_vlm_status(f"observing ({delay:.1f}s)")
            if self.state.wait_or_stop(delay):
                return None

        latest = self.get_latest_frame()
        return latest if latest is not None else pending.frame

    def _process_incident(self, pending: PendingIncident) -> None:
        """Verify with Gemma 4 first, filter false alarms, then alert and store."""
        self.robot.stop()
        snapshot_frame = self._capture_snapshot_after_delay(pending)
        if snapshot_frame is None:
            return

        alarm_activated = False
        try:
            started_at = pending.detected_monotonic
            timestamp = utc_now()
            incident_id = new_id()

            self.state.set_vlm_status(f"analyzing ({self.config.vlm_model})")
            self.state.increment_vlm_calls()
            vlm_result = self.vlm_analyzer.analyze_frame(snapshot_frame, timestamp)
            self.state.set_vlm_status(
                "fallback"
                if vlm_result.used_fallback
                else f"ready (warm: {self.config.vlm_model})"
            )

            obs = vlm_result.observation
            if not vlm_result.used_fallback and not obs.is_relevant_incident:
                self.state.increment_false_alarms_filtered()
                self.state.set_vlm_verdict(
                    f"Vals alarm gefilterd: {obs.description_nl}",
                    obs.risk_level,
                )
                print(
                    f"[VLM] Vals alarm gefilterd ({obs.scene_category}): "
                    f"{obs.description_nl}"
                )
                return

            should_alarm = RISK_RANK[obs.risk_level] >= RISK_RANK[self.config.alarm_min_risk]
            should_discord = RISK_RANK[obs.risk_level] >= RISK_RANK[self.config.discord_min_risk]
            self.state.set_vlm_verdict(obs.description_nl, obs.risk_level)

            if should_alarm:
                self.state.promote_to_alerting()
                if self.state.get_robot_pose() == "sitting":
                    print(
                        f"[ALERT] Risico={obs.risk_level.upper()} -> Alarm activeren!"
                    )
                    self.robot.activate_alarm()
                    alarm_activated = True
                    self.state.set_alarm_active(True)
                else:
                    print(
                        "[ALERT] Alarm overgeslagen: robot is niet in zit-houding "
                        f"(pose={self.state.get_robot_pose()})"
                    )

            snapshot_path = self.storage.save_snapshot(
                snapshot_frame,
                incident_id=incident_id,
                timestamp=timestamp,
            )
            pre_notify_latency = round(time.monotonic() - started_at, 3)
            report_nl = format_dutch_report(obs, timestamp, alarm_activated=should_alarm)

            draft_record = IncidentRecord(
                incident_id=incident_id,
                timestamp=timestamp,
                trigger_reason=pending.event.trigger_reason,
                change_ratio=pending.event.change_ratio,
                description_nl=obs.description_nl,
                risk_level=obs.risk_level,
                report_nl=report_nl,
                latency_seconds=pre_notify_latency,
                image_path=str(snapshot_path),
                discord_status="skipped",
                discord_detail="",
                vlm_used_fallback=vlm_result.used_fallback,
                is_relevant_incident=obs.is_relevant_incident,
                scene_category=obs.scene_category,
                observed_objects=list(obs.observed_objects),
                alarm_activated=should_alarm,
            )

            if should_discord:
                notify_result = self.notifier.send_alert(draft_record, snapshot_path)
            else:
                notify_result = NotificationResult(
                    status="skipped",
                    detail=f"Risk '{obs.risk_level}' below DISCORD_MIN_RISK '{self.config.discord_min_risk}'",
                    attempts=0,
                )

            e2e_latency_seconds = round(time.monotonic() - started_at, 3)
            final_record = draft_record.model_copy(
                update={
                    "latency_seconds": e2e_latency_seconds,
                    "discord_status": notify_result.status,
                    "discord_detail": notify_result.detail,
                }
            )
            self.storage.save_incident(final_record)
            self.state.record_incident(final_record.incident_id)

            print(
                f"[ALERT] {final_record.report_nl} "
                f"(e2e latency: {final_record.latency_seconds:.2f}s, VLM: {pre_notify_latency:.2f}s)"
            )

            # After the report, so a slow robot reply never delays Discord.
            if alarm_activated and self.config.bark_on_incident and not vlm_result.used_fallback:
                self.robot.bark()

            if should_alarm:
                self.state.wait_or_stop(self.config.alert_cooldown_seconds)
        finally:
            if alarm_activated:
                try:
                    self.robot.clear_alarm()
                except Exception as error:
                    print(f"[ALERT] Kon alarm niet wissen: {error}")
            self.state.set_alarm_active(False)
            self.detector.reset()
            if not self.state.is_stopped():
                self.state.set_dog_state(DogState.SETTLING)

    def operator_loop(self) -> None:
        """Handle dashboard commands at any time, in their own thread."""
        while not self.state.wait_or_stop(0.2):
            try:
                if take_operator_command(self.config.control_file) == "bark":
                    print("[OPERATOR] Blaf vanaf dashboard")
                    self.robot.bark()
            except Exception as error:
                print(f"[OPERATOR] Commando mislukt: {error}")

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
