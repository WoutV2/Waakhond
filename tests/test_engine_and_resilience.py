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
from src.camera import CameraStream, SyntheticCamera
from src.config import WatchdogConfig
from src.detector import StationaryMotionDetector
from src.engine import PendingIncident, WatchdogEngine
from src.models import DogState, IncidentRecord, MotionDetectionEvent, WatchdogStatus
from src.notifier import DiscordNotifier
from src.robot_adapter import LocalMockRobotAdapter, UdpRobotAdapter
from src.state import SharedWatchdogState
from src.storage import IncidentStorage
from src.vlm_analyzer import VlmAnalyzer


class FakeVlmClient:
    """Top-level stub Ollama client counting calls and recording timestamps."""

    def __init__(self) -> None:
        self.call_count = 0
        self.call_timestamps: list[float] = []

    def chat(self, **kwargs: object) -> dict[str, object]:
        """Return a canned high-risk Gemma 4 JSON observation."""
        del kwargs
        self.call_count += 1
        self.call_timestamps.append(time.monotonic())
        return {
            "message": {
                "content": '{"description_nl": "Persoon loopt voorbij met een doos", "risk_level": "hoog"}'
            }
        }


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
) -> tuple[WatchdogEngine, FakeVlmClient]:
    """Assemble an offline WatchdogEngine wired to fast deterministic test doubles."""
    active_camera = camera if camera is not None else SyntheticCamera()
    active_robot = (
        robot
        if robot is not None
        else LocalMockRobotAdapter(enable_beep=False, simulate_delay=False)
    )
    fake_vlm_client = FakeVlmClient()
    engine = WatchdogEngine(
        config=config,
        camera=active_camera,
        robot=active_robot,
        detector=StationaryMotionDetector(confirm_frames=confirm_frames),
        vlm_analyzer=VlmAnalyzer(client=fake_vlm_client),
        notifier=DiscordNotifier(webhook_url=""),
        storage=IncidentStorage(config.incidents_file, config.snapshots_dir),
        state=SharedWatchdogState(state_file=config.state_file),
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
