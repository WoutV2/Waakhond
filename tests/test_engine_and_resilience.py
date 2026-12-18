"""Offline integration & resilience tests for WatchdogEngine, CameraStream, Robot, and Storage."""
from __future__ import annotations

import runpy
import socket
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import pytest
from src.camera import CameraStream, SyntheticCamera, create_camera
from src.config import WatchdogConfig
from src.detector import StationaryMotionDetector
from src.engine import PendingIncident, WatchdogEngine
from src.models import (
    BoundingBox,
    DogState,
    IncidentRecord,
    MotionDetectionEvent,
    OperatorCommand,
    WatchdogStatus,
)
from src.notifier import DiscordNotifier
from src.robot_adapter import LocalMockRobotAdapter, UdpRobotAdapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage, OperatorControlChannel
from src.vlm_analyzer import VlmAnalyzer


class FakeVlmClient:
    """Top-level stub Ollama client counting calls and recording scripted JSON verdicts."""

    def __init__(self, payloads: list[str] | None = None) -> None:
        self.call_count = 0
        self.call_timestamps: list[float] = []
        self.payloads = list(payloads) if payloads else []
        self.received_image_counts: list[int] = []
        self.received_images: list[list[bytes]] = []

    def chat(self, **kwargs: object) -> dict[str, object]:
        """Return the next scripted Gemma 4 JSON observation (or default high-risk)."""
        messages = kwargs.get("messages", [])
        has_images = (
            isinstance(messages, list)
            and len(messages) > 1
            and isinstance(messages[1], dict)
            and "images" in messages[1]
        )
        if not has_images:
            return {"message": {"content": "OK"}}

        self.call_count += 1
        self.call_timestamps.append(time.monotonic())
        imgs = messages[1]["images"]  # type: ignore[index]
        self.received_image_counts.append(len(imgs))
        self.received_images.append(list(imgs))

        content = (
            self.payloads.pop(0)
            if self.payloads
            else '{"description_nl": "Persoon loopt voorbij met een doos", "risk_level": "hoog"}'
        )
        return {"message": {"content": content}}


class FakeFlakyCapture:
    """Top-level stub OpenCV capture that drops frames before succeeding."""

    def __init__(self, succeed_reads: int, fail_after: int | None = None) -> None:
        self._opened = True
        self._reads = 0
        self._succeed_reads = succeed_reads
        self._fail_after = fail_after

    def isOpened(self) -> bool:
        """Return True until `release()` is called."""
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        """Return synthetic frames until the configured failure threshold."""
        self._reads += 1
        if self._fail_after is not None and self._reads > self._fail_after:
            return False, None
        if self._succeed_reads <= 0:
            return False, None
        return True, np.zeros((40, 40, 3), dtype=np.uint8)

    def release(self) -> None:
        """Mark the fake capture closed."""
        self._opened = False


class FlakyCaptureFactory:
    """Top-level factory returning a dropping capture first, then a healthy one."""

    def __init__(self) -> None:
        self.attempts = 0

    def __call__(self, source: int | str) -> FakeFlakyCapture:
        """Create a flaky capture on the first open and a stable capture thereafter."""
        del source
        self.attempts += 1
        if self.attempts == 1:
            return FakeFlakyCapture(succeed_reads=1, fail_after=1)
        return FakeFlakyCapture(succeed_reads=10, fail_after=None)


def make_test_frame(bright_box: bool = False) -> np.ndarray:
    """Generate a deterministic 120x160 BGR test frame."""
    frame = np.full((120, 160, 3), 50, dtype=np.uint8)
    if bright_box:
        cv2.rectangle(frame, (30, 20), (130, 100), (240, 240, 240), thickness=-1)
    return frame


def create_test_engine(
    config: WatchdogConfig,
    *,
    camera: SyntheticCamera | None = None,
    robot: LocalMockRobotAdapter | None = None,
    confirm_frames: int = 3,
    vlm_payloads: list[str] | None = None,
) -> tuple[WatchdogEngine, FakeVlmClient]:
    """Assemble an offline WatchdogEngine wired to fast deterministic test doubles."""
    active_camera = camera if camera is not None else SyntheticCamera()
    active_robot = (
        robot
        if robot is not None
        else LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    )
    fake_vlm_client = FakeVlmClient(payloads=vlm_payloads)
    engine = WatchdogEngine(
        config=config,
        camera=active_camera,
        robot=active_robot,
        detector=StationaryMotionDetector(confirm_frames=confirm_frames),
        vlm_analyzer=VlmAnalyzer(client=fake_vlm_client),
        notifier=DiscordNotifier(webhook_url=""),
        storage=IncidentStorage(config.incidents_file, config.snapshots_dir),
        state=SharedWatchdogState(state_file=config.state_file),
        control_channel=OperatorControlChannel(config.control_file),
    )
    return engine, fake_vlm_client


def test_engine_ignores_motion_while_patrolling_and_settling(tmp_path: Path) -> None:
    """Verify frames captured during PATROLLING and SETTLING never trigger detection."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        patrol_step_seconds=0.1,
        settle_seconds=0.15,
        watch_window_seconds=0.25,
        alert_cooldown_seconds=0.05,
        motion_confirm_frames=2,
        mock_enable_beep=False,
    )
    engine, fake_vlm_client = create_test_engine(config, confirm_frames=2)

    engine.state.set_dog_state(DogState.PATROLLING)
    for idx in range(6):
        engine._handle_camera_frame(make_test_frame(bright_box=(idx % 2 == 1)))

    engine.state.set_dog_state(DogState.SETTLING)
    for idx in range(6):
        engine._handle_camera_frame(make_test_frame(bright_box=(idx % 2 == 1)))

    snapshot = engine.state.snapshot()
    assert fake_vlm_client.call_count == 0
    assert snapshot.confirmed_triggers == 0
    assert snapshot.motion_checks_skipped == 12
    engine.stop(join_timeout=1.0)


def test_engine_end_to_end_watching_trigger_and_clean_shutdown(tmp_path: Path) -> None:
    """Verify full WATCHING -> ALERTING -> VLM -> storage flow and sub-2s shutdown."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        patrol_step_seconds=0.05,
        settle_seconds=0.05,
        watch_window_seconds=2.0,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=0.05,
        motion_confirm_frames=2,
        stationary_only=True,
        mock_enable_beep=False,
    )
    camera = SyntheticCamera()
    robot = LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    engine, fake_vlm_client = create_test_engine(
        config,
        camera=camera,
        robot=robot,
        confirm_frames=2,
    )
    engine.start()

    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        if engine.state.get_dog_state() == DogState.WATCHING:
            break
        time.sleep(0.02)
    assert engine.state.get_dog_state() == DogState.WATCHING

    time.sleep(0.1)
    camera.set_motion_visible(True)

    incidents: list[IncidentRecord] = []
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        incidents = engine.storage.load_incidents()
        if incidents:
            break
        time.sleep(0.05)

    shutdown_start = time.monotonic()
    engine.stop(join_timeout=2.0)
    shutdown_elapsed = time.monotonic() - shutdown_start

    assert shutdown_elapsed < 2.0
    assert engine.state.get_dog_state() == DogState.STOPPED
    assert len(incidents) >= 1
    assert fake_vlm_client.call_count >= 1
    assert incidents[0].risk_level == "hoog"
    assert Path(incidents[0].image_path).exists()

    actions = [cmd.action for cmd in robot.command_history]
    assert "stop" in actions
    assert "alarm" in actions


def test_engine_waits_capture_delay_and_uses_fresh_frame(tmp_path: Path) -> None:
    """Verify incident handling waits `capture_delay_seconds` and analyzes the freshest frame."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.25,
        alert_cooldown_seconds=0.05,
        mock_enable_beep=False,
    )
    engine, fake_vlm_client = create_test_engine(config)
    engine.state.set_patrol_info("sitting", "Test")

    initial_frame = np.full((80, 80, 3), 20, dtype=np.uint8)
    fresh_frame = np.full((80, 80, 3), 220, dtype=np.uint8)
    engine._set_latest_frame(fresh_frame)

    pending = PendingIncident(
        frame=initial_frame,
        event=MotionDetectionEvent(change_ratio=0.15, consecutive_frames=3),
    )

    started_at = time.monotonic()
    engine._process_incident(pending)

    assert len(fake_vlm_client.call_timestamps) == 1
    waited_s = fake_vlm_client.call_timestamps[0] - started_at
    assert waited_s >= 0.2

    saved = engine.storage.load_incidents()
    assert len(saved) == 1
    saved_img = cv2.imread(saved[0].image_path)
    assert saved_img is not None
    assert float(saved_img.mean()) > 180.0
    engine.stop(join_timeout=1.0)


def test_only_http_camera_is_rotated(tmp_path: Path) -> None:
    """The dog camera (http stream) is turned by CAMERA_ROTATE; a webcam never is."""
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    frame[0, 0] = 255  # top-left pixel
    capture = SimpleNamespace(isOpened=lambda: True, read=lambda: (True, frame), release=lambda: None)

    def camera_for(source: str, rotate: int) -> CameraStream:
        camera = create_camera(
            WatchdogConfig(data_dir=tmp_path, camera_source=source, camera_rotate=rotate)
        )
        camera._capture_factory = lambda _source: capture
        return camera

    upside_down = camera_for("http://10.0.0.2:81/stream", 180).read_frame()
    assert upside_down[1, 2].tolist() == [255, 255, 255]
    assert camera_for("http://10.0.0.2:81/stream", 90).read_frame().shape == (3, 2, 3)
    assert camera_for("0", 180).read_frame()[0, 0].tolist() == [255, 255, 255]


def test_camera_stream_auto_reconnects_after_dropped_frame(
    noop_sleep: Callable[[float], None],
) -> None:
    """Verify CameraStream reconnects automatically when OpenCV drops a frame."""
    factory = FlakyCaptureFactory()
    stream = CameraStream(
        source=0,
        capture_factory=factory,
        reconnect_delays=(0.01, 0.02),
        sleep_func=noop_sleep,
    )

    first = stream.read_frame()
    assert first is not None
    assert stream.status() == "connected"

    dropped = stream.read_frame()
    assert dropped is None
    assert stream.status() == "reconnecting"

    recovered = stream.read_frame()
    assert recovered is not None
    assert stream.status() == "connected"
    assert factory.attempts == 2
    stream.close()


def test_patrol_walks_watches_and_turns_on_distance(tmp_path: Path) -> None:
    """Verify free path -> walk, failed reading -> stop, obstacle -> sit and watch, then turn."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        settle_seconds=0.0,
        watch_window_seconds=0.05,
        mock_enable_beep=False,
    )
    robot = LocalMockRobotAdapter(
        enable_beep=False,
        simulate_delay=False,
        distance_sequence=[
            120.0, None, 6142.3, 20.0,  # walk, sensor error, missed echo, obstacle
            289.3, 20.0, 52.0,  # still blocked despite one missed echo
            20.0, 20.0, 20.0,  # too close to turn: back up
            52.0, 52.0, 52.0,  # room again: turn
            120.0,
        ],
    )
    engine, _ = create_test_engine(config, robot=robot)
    engine.BACK_SECONDS = engine.TURN_SECONDS = 0.1
    engine.TURNS = 1

    for _ in range(5):
        engine._run_patrol_cycle()

    assert [cmd.action for cmd in robot.command_history] == [
        "stand", "distance", "forward",
        "distance", "stop",
        "distance", "distance", "stop", "sit",
        "stand", "distance", "distance", "distance", "stop",
        "distance", "distance", "distance", "backward",
        "distance", "distance", "distance", "turn_right",
        "distance", "forward",
    ]
    engine.stop(join_timeout=1.0)


def test_esp32_script_survives_sensor_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify a failing sensor is answered with an error instead of stopping the UDP server."""

    class FakeSonar:
        readings = [OSError("I2C"), 55]

        def getDistance(self) -> int:
            reading = self.readings.pop(0)
            if isinstance(reading, Exception):
                raise reading
            return reading

    fakes = {
        "network": {},
        "Hiwonder": {},
        "HW_MechDog": {"MechDog": None},
        "Hiwonder_IIC": {},
    }
    for name, attributes in fakes.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    script = Path(__file__).parents[1] / "esp32" / "esp32_watchdog_template.py"
    firmware = runpy.run_path(str(script))

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    firmware["start_udp_server"].__globals__.update(UDP_PORT=port, sonar=FakeSonar())
    server = threading.Thread(
        target=firmware["start_udp_server"],
        args=(
            SimpleNamespace(move=lambda *args: None),
            SimpleNamespace(isconnected=lambda: True),
            None,
        ),
        daemon=True,
    )
    server.start()
    time.sleep(0.3)

    robot = UdpRobotAdapter("01", "127.0.0.1", port, timeout_seconds=1.0)
    assert robot.read_distance_cm() is None
    assert robot.read_distance_cm() == 55.0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as client:
        client.sendto(b"SHUTDOWN", ("127.0.0.1", port))
    server.join(timeout=2.0)
    assert not server.is_alive()


def test_motion_ignored_when_not_sitting(tmp_path: Path) -> None:
    """Verify motion frames while standing never trigger ALERTING, VLM calls, or alarms."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        motion_confirm_frames=2,
        mock_enable_beep=False,
    )
    robot = LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    engine, fake_vlm_client = create_test_engine(config, robot=robot, confirm_frames=2)

    engine.state.set_patrol_info("standing", "Vooruit (1/2)")
    engine.state.set_dog_state(DogState.WATCHING)

    for idx in range(6):
        engine._handle_camera_frame(make_test_frame(bright_box=(idx % 2 == 1)))

    assert engine.state.try_enter_alerting() is False
    assert engine.state.get_dog_state() == DogState.WATCHING
    assert fake_vlm_client.call_count == 0
    assert engine.state.snapshot().confirmed_triggers == 0
    assert "alarm" not in [cmd.action for cmd in robot.command_history]
    engine.stop(join_timeout=1.0)


def test_failed_sit_prevents_watching_transition(tmp_path: Path) -> None:
    """Verify `_run_patrol_cycle` refuses WATCHING and keeps standing if `sit()` fails."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        stationary_only=True,
        settle_seconds=0.05,
        watch_window_seconds=0.1,
        mock_enable_beep=False,
    )

    class FailingSitRobot(LocalMockRobotAdapter):
        def sit(self) -> WatchdogStatus:
            return WatchdogStatus(
                command_id="sit-fail",
                robot_id=self.robot_id,
                status="unknown",
                detail="UDP timeout",
            )

    robot = FailingSitRobot(enable_beep=False, simulate_delay=False)
    engine, _ = create_test_engine(config, robot=robot)
    engine._run_patrol_cycle()

    assert engine.state.get_dog_state() != DogState.WATCHING
    assert engine.state.get_robot_pose() == "standing"
    engine.stop(join_timeout=1.0)


def test_storage_writes_and_loads_incidents_newest_first(tmp_path: Path) -> None:
    """Verify IncidentStorage saves snapshots and returns JSONL incidents newest-first."""
    storage = IncidentStorage(
        incidents_file=tmp_path / "incidents.jsonl",
        snapshots_dir=tmp_path / "snapshots",
    )
    frame = make_test_frame(bright_box=True)
    t1 = datetime(2026, 12, 16, 14, 0, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 12, 16, 14, 5, 0, tzinfo=timezone.utc)

    img1 = storage.save_snapshot(frame, "id-1", t1)
    img2 = storage.save_snapshot(frame, "id-2", t2)

    rec1 = IncidentRecord(
        incident_id="id-1",
        timestamp=t1,
        trigger_reason="stationary_motion",
        change_ratio=0.05,
        description_nl="Eerste melding",
        risk_level="laag",
        report_nl="Incident om 14:00. Eerste melding. Risico: laag.",
        latency_seconds=1.1,
        image_path=str(img1),
        discord_status="dry_run",
    )
    rec2 = IncidentRecord(
        incident_id="id-2",
        timestamp=t2,
        trigger_reason="stationary_motion",
        change_ratio=0.18,
        description_nl="Tweede melding",
        risk_level="hoog",
        report_nl="Incident om 14:05. Tweede melding. Risico: hoog.",
        latency_seconds=2.3,
        image_path=str(img2),
        discord_status="sent",
    )

    storage.save_incident(rec1)
    storage.save_incident(rec2)

    loaded = storage.load_incidents()
    assert len(loaded) == 2
    assert loaded[0].incident_id == "id-2"
    assert loaded[1].incident_id == "id-1"


def test_vlm_false_alarm_is_filtered_without_buzzer_or_storage(tmp_path: Path) -> None:
    """Verify VLM `is_relevant_incident=false` suppresses alarm, Discord, and storage."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=0.05,
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
    )
    robot = LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    engine, _ = create_test_engine(
        config,
        robot=robot,
        vlm_payloads=[
            '{"description_nl": "Lege kamer met lichtverschuiving.", '
            '"risk_level": "laag", "is_relevant_incident": false, '
            '"scene_category": "licht_of_schaduw"}'
        ],
    )
    engine.state.set_patrol_info("sitting", "Test")
    engine.state.set_dog_state(DogState.ANALYZING)

    pending = PendingIncident(
        frame=make_test_frame(bright_box=True),
        event=MotionDetectionEvent(change_ratio=0.12, consecutive_frames=3),
        baseline_frame=make_test_frame(bright_box=False),
    )
    engine._process_incident(pending)

    snap = engine.state.snapshot()
    assert snap.false_alarms_filtered == 1
    assert engine.storage.load_incidents() == []
    assert "alarm" not in [cmd.action for cmd in robot.command_history]
    engine.stop(join_timeout=1.0)


def test_risk_gating_logs_laag_quietly_and_alarms_on_middel_hoog(tmp_path: Path) -> None:
    """Verify `laag` logs without buzzer/Discord while `middel` activates alarm."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=0.02,
        incident_dedup_window_seconds=30.0,
        alarm_min_risk="middel",
        discord_min_risk="middel",
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
    )
    robot = LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    engine, _ = create_test_engine(
        config,
        robot=robot,
        vlm_payloads=[
            '{"description_nl": "Persoon loopt rustig voorbij.", "risk_level": "laag", "is_relevant_incident": true, "scene_category": "persoon"}',
            '{"description_nl": "Persoon staat stil met onduidelijk voorwerp.", "risk_level": "middel", "is_relevant_incident": true, "scene_category": "persoon"}',
        ],
    )
    engine.state.set_patrol_info("sitting", "Test")

    # 1. `laag` risk: saved quietly, no alarm, discord_status == skipped.
    engine.state.set_dog_state(DogState.ANALYZING)
    engine._process_incident(
        PendingIncident(
            frame=make_test_frame(bright_box=True),
            event=MotionDetectionEvent(change_ratio=0.10, consecutive_frames=3),
            baseline_frame=make_test_frame(bright_box=False),
        )
    )
    incidents = engine.storage.load_incidents()
    assert len(incidents) == 1
    assert incidents[0].alarm_activated is False
    assert incidents[0].discord_status == "skipped"
    assert incidents[0].baseline_image_path is not None
    assert Path(incidents[0].baseline_image_path).exists()
    assert "alarm" not in [cmd.action for cmd in robot.command_history]

    # 2. Follow-up `middel` risk escalates above `laag` and triggers alarm!
    engine.state.set_dog_state(DogState.ANALYZING)
    engine._process_incident(
        PendingIncident(
            frame=make_test_frame(bright_box=True),
            event=MotionDetectionEvent(change_ratio=0.15, consecutive_frames=3),
            baseline_frame=make_test_frame(bright_box=False),
        )
    )
    incidents = engine.storage.load_incidents()
    assert len(incidents) == 2
    assert incidents[0].alarm_activated is True
    assert incidents[0].escalated_from == "laag"
    assert "alarm" in [cmd.action for cmd in robot.command_history]
    engine.stop(join_timeout=1.0)


def test_deduplication_suppresses_repeat_and_escalates_on_higher_risk(tmp_path: Path) -> None:
    """Verify repeated `middel` incidents suppress duplicates, while `hoog` escalates."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=0.02,
        incident_dedup_window_seconds=30.0,
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
    )
    robot = LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    engine, _ = create_test_engine(
        config,
        robot=robot,
        vlm_payloads=[
            '{"description_nl": "Persoon staat in deuropening.", "risk_level": "middel", "is_relevant_incident": true}',
            '{"description_nl": "Zelfde persoon staat nog steeds in deuropening.", "risk_level": "middel", "is_relevant_incident": true}',
            '{"description_nl": "Persoon heeft nu een breekijzer vast.", "risk_level": "hoog", "is_relevant_incident": true}',
        ],
    )
    engine.state.set_patrol_info("sitting", "Test")

    for _ in range(3):
        engine.state.set_dog_state(DogState.ANALYZING)
        engine._process_incident(
            PendingIncident(
                frame=make_test_frame(bright_box=True),
                event=MotionDetectionEvent(change_ratio=0.18, consecutive_frames=3),
            )
        )

    incidents = engine.storage.load_incidents()
    assert len(incidents) == 2
    assert incidents[0].risk_level == "hoog"
    assert incidents[0].escalated_from == "middel"
    assert incidents[1].suppressed_duplicates == 1
    assert engine.state.snapshot().duplicates_suppressed == 1
    assert [cmd.action for cmd in robot.command_history].count("alarm") == 2
    engine.stop(join_timeout=1.0)


def test_best_frame_picker_prefers_sharp_active_frame_over_empty_or_blurry(
    tmp_path: Path,
) -> None:
    """Verify `_observe_and_select_snapshot` selects sharp active frame over empty frame."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.35,
        motion_area_threshold=0.025,
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
    )
    engine, _ = create_test_engine(config)
    calm = make_test_frame(bright_box=False)
    engine.detector.set_baseline(calm)

    # Trigger frame has sharp bright box with crisp edges.
    sharp_active = make_test_frame(bright_box=True)
    cv2.line(sharp_active, (40, 30), (120, 90), (20, 20, 20), 2)

    # Later frame in buffer has person gone (empty room) — must NOT overwrite sharp_active!
    engine._set_latest_frame(calm)

    pending = PendingIncident(
        frame=sharp_active,
        event=MotionDetectionEvent(change_ratio=0.25, consecutive_frames=3),
    )
    selected = engine._observe_and_select_snapshot(pending)
    assert selected is not None
    chosen_frame, chosen_ratio, _ = selected
    assert chosen_ratio >= 0.025
    assert float(chosen_frame.mean()) > float(calm.mean())
    engine.stop(join_timeout=1.0)


def test_operator_control_channel_exits_cooldown_and_updates_status(tmp_path: Path) -> None:
    """Verify dashboard OperatorCommand wakes alert cooldown early and updates JSONL."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=5.0,
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
    )
    engine, _ = create_test_engine(config)
    engine.state.set_patrol_info("sitting", "Test")
    engine.state.set_dog_state(DogState.ANALYZING)

    def send_ack_soon() -> None:
        time.sleep(0.15)
        incidents = engine.storage.load_incidents()
        target_id = incidents[0].incident_id if incidents else None
        engine.control_channel.send_command(
            OperatorCommand(action="mark_false_alarm", incident_id=target_id)
        )

    helper = __import__("threading").Thread(target=send_ack_soon, daemon=True)
    helper.start()

    started = time.monotonic()
    engine._process_incident(
        PendingIncident(
            frame=make_test_frame(bright_box=True),
            event=MotionDetectionEvent(change_ratio=0.2, consecutive_frames=3),
        )
    )
    elapsed = time.monotonic() - started
    helper.join(timeout=1.0)

    assert elapsed < 2.0
    loaded = engine.storage.load_incidents()
    assert len(loaded) == 1
    assert loaded[0].status == "false_alarm"
    engine.stop(join_timeout=1.0)


def test_engine_keeps_baseline_and_live_boxes_during_analyzing_and_alerting(
    tmp_path: Path,
) -> None:
    """Verify ANALYZING and ALERTING keep baseline locked and emit live boxes without reset."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        motion_confirm_frames=2,
        mock_enable_beep=False,
    )
    engine, _ = create_test_engine(config, confirm_frames=2)
    engine.state.set_patrol_info("sitting", "Test")
    engine.state.set_dog_state(DogState.WATCHING)

    calm = make_test_frame(bright_box=False)
    motion = make_test_frame(bright_box=True)

    # Lock baseline and trigger transition into ANALYZING.
    engine._handle_camera_frame(calm)
    engine._handle_camera_frame(motion)
    engine._handle_camera_frame(motion)
    assert engine.state.get_dog_state() == DogState.ANALYZING
    assert engine.detector.has_locked_baseline() is True

    # During ANALYZING, detector must NOT reset and must keep producing live boxes.
    engine._handle_camera_frame(motion)
    boxes_analyzing, mode_analyzing = engine.get_latest_overlay_state()
    assert engine.detector.has_locked_baseline() is True
    assert len(boxes_analyzing) >= 1
    assert mode_analyzing == "analyzing"
    assert engine.state.snapshot().motion_checks_skipped == 0

    # During ALERTING, detector must still keep baseline locked and emit "alert" mode.
    engine.state.set_dog_state(DogState.ALERTING)
    engine._handle_camera_frame(motion)
    boxes_alert, mode_alert = engine.get_latest_overlay_state()
    assert engine.detector.has_locked_baseline() is True
    assert len(boxes_alert) >= 1
    assert mode_alert == "alert"
    assert engine.state.snapshot().motion_checks_skipped == 0
    engine.stop(join_timeout=1.0)


def test_engine_patrolling_emits_preview_boxes_without_triggering(tmp_path: Path) -> None:
    """Verify PATROLLING/SETTLING emit visual preview boxes while keeping zero alerts/VLM calls."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        motion_confirm_frames=2,
        mock_enable_beep=False,
    )
    engine, fake_vlm_client = create_test_engine(config, confirm_frames=2)
    engine.state.set_patrol_info("standing", "Vooruit (1/2)")
    engine.state.set_dog_state(DogState.PATROLLING)

    calm = make_test_frame(bright_box=False)
    for _ in range(8):
        engine._handle_camera_frame(calm)

    motion = make_test_frame(bright_box=True)
    engine._handle_camera_frame(motion)
    boxes, mode = engine.get_latest_overlay_state()
    snap = engine.state.snapshot()

    assert len(boxes) >= 1
    assert mode == "preview"
    assert snap.motion_checks_skipped == 9
    assert snap.confirmed_triggers == 0
    assert fake_vlm_client.call_count == 0
    engine.stop(join_timeout=1.0)


def test_incident_saves_clean_and_annotated_snapshots_and_sends_clean_to_vlm(
    tmp_path: Path,
) -> None:
    """Verify clean frame goes to VLM & image_path while annotated_image_path holds boxes."""
    config = WatchdogConfig(
        data_dir=tmp_path,
        capture_delay_seconds=0.0,
        alert_cooldown_seconds=0.02,
        vlm_warmup_on_start=False,
        mock_enable_beep=False,
        annotate_snapshots=True,
    )
    engine, fake_vlm_client = create_test_engine(config)
    engine.state.set_patrol_info("sitting", "Test")
    engine.state.set_dog_state(DogState.ANALYZING)

    raw_frame = make_test_frame(bright_box=True)
    baseline_frame = make_test_frame(bright_box=False)
    boxes = [BoundingBox(x=30, y=20, w=100, h=80)]

    pending = PendingIncident(
        frame=raw_frame,
        event=MotionDetectionEvent(
            change_ratio=0.35,
            consecutive_frames=3,
            bounding_boxes=boxes,
        ),
        baseline_frame=baseline_frame,
        bounding_boxes=boxes,
    )
    engine._process_incident(pending)

    incidents = engine.storage.load_incidents()
    assert len(incidents) == 1
    record = incidents[0]
    assert record.annotated_image_path is not None
    assert Path(record.image_path).exists()
    assert Path(record.annotated_image_path).exists()

    clean_saved = cv2.imread(record.image_path)
    annotated_saved = cv2.imread(record.annotated_image_path)
    assert clean_saved is not None and annotated_saved is not None
    assert not np.array_equal(clean_saved, annotated_saved)

    # Verify VLM received the un-annotated current frame (last image in dual-image call).
    assert len(fake_vlm_client.received_images) == 1
    assert len(fake_vlm_client.received_images[0]) == 2
    vlm_sent_bytes = fake_vlm_client.received_images[0][-1]
    vlm_decoded = cv2.imdecode(np.frombuffer(vlm_sent_bytes, np.uint8), cv2.IMREAD_COLOR)
    assert vlm_decoded is not None
    diff_vs_clean = float(np.mean(np.abs(vlm_decoded.astype(np.int16) - clean_saved.astype(np.int16))))
    diff_vs_annotated = float(
        np.mean(np.abs(vlm_decoded.astype(np.int16) - annotated_saved.astype(np.int16)))
    )
    assert diff_vs_clean < diff_vs_annotated
    assert diff_vs_clean < 2.0
    engine.stop(join_timeout=1.0)
