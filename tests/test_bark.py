"""Offline tests for the bark command: model rules, mock playback, and UDP wire format."""
from __future__ import annotations

import socket
import time
from pathlib import Path
import pytest
from pydantic import ValidationError
import src.robot_adapter as robot_adapter
from src.config import WAAKHOND_DIR, WatchdogConfig
from src.models import WatchdogCommand
from tools import bark_test


def test_bark_takes_no_duration() -> None:
    """Verify bark is an instant action like sit and alarm."""
    assert WatchdogCommand(robot_id="01", action="bark").duration_s is None
    with pytest.raises(ValidationError):
        WatchdogCommand(robot_id="01", action="bark", duration_s=1.0)


def test_bark_sound_path_is_resolved_from_repo_root() -> None:
    """Verify the default and relative overrides point inside the repo."""
    assert WatchdogConfig().bark_sound_path.is_file()
    assert WatchdogConfig(bark_sound_path="x.mp3").bark_sound_path == WAAKHOND_DIR / "x.mp3"


def test_mock_records_bark_and_plays_configured_sound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the mock adapter records bark and plays the sound off the calling thread."""
    played: list[Path] = []
    monkeypatch.setattr(robot_adapter, "play_bark_sound", played.append)
    robot = robot_adapter.LocalMockRobotAdapter(bark_sound_path=Path("woef.mp3"))

    assert robot.bark().status == "acknowledged"
    assert robot.bark_thread is not None
    robot.bark_thread.join(timeout=2.0)

    assert played == [Path("woef.mp3")]
    assert [cmd.action for cmd in robot.command_history] == ["bark"]


@pytest.mark.parametrize("file_exists", [False, True])
def test_bark_falls_back_to_beep(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    file_exists: bool,
) -> None:
    """Verify a missing file or failing playback beeps instead of raising."""
    sound = tmp_path / "woef.mp3"
    if file_exists:
        sound.write_bytes(b"not an mp3")

    def broken_playback(path: Path) -> None:
        raise OSError("no audio device")

    beeps: list[bool] = []
    monkeypatch.setattr(robot_adapter, "winsound", object())
    monkeypatch.setattr(robot_adapter, "_play_mp3", broken_playback)
    monkeypatch.setattr(robot_adapter, "play_alarm_beep", lambda: beeps.append(True))

    robot_adapter.play_bark_sound(sound)

    assert beeps == [True]


def test_udp_adapter_sends_bark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bark goes over the wire as BARK and an OK reply is acknowledged."""
    sent: list[bytes] = []

    class FakeSocket:
        def __init__(self, *args: object) -> None:
            pass

        def __enter__(self) -> FakeSocket:
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def settimeout(self, timeout: float) -> None:
            pass

        def sendto(self, payload: bytes, address: tuple[str, int]) -> None:
            sent.append(payload)

        def recvfrom(self, size: int) -> tuple[bytes, tuple[str, int]]:
            return b"OK:BARK", ("10.0.0.5", 5005)

    monkeypatch.setattr(socket, "socket", FakeSocket)
    robot = robot_adapter.UdpRobotAdapter("01", "10.0.0.5", 5005)

    assert robot.bark().status == "acknowledged"
    assert sent == [b"BARK"]


def test_bark_tool_waits_for_the_mock_sound(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify tools/bark_test.py uses the mock by default and waits for playback."""
    finished: list[Path] = []

    def slow_playback(path: Path) -> None:
        time.sleep(0.1)
        finished.append(path)

    monkeypatch.setattr(robot_adapter, "play_bark_sound", slow_playback)
    monkeypatch.setenv("ROBOT_BACKEND", "udp")

    assert bark_test.main([]) == 0
    assert len(finished) == 1
