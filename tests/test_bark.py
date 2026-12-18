"""Offline tests for the bark command: model rules, mock beep, firmware, and UDP wire format."""
from __future__ import annotations

import runpy
import socket
import sys
import threading
import time
from types import SimpleNamespace
import pytest
from pydantic import ValidationError
import src.robot_adapter as robot_adapter
from src.config import WAAKHOND_DIR
from src.models import WatchdogCommand
from tools import bark_test


def test_bark_takes_no_duration() -> None:
    """Verify bark is an instant action like sit and alarm."""
    assert WatchdogCommand(robot_id="01", action="bark").duration_s is None
    with pytest.raises(ValidationError):
        WatchdogCommand(robot_id="01", action="bark", duration_s=1.0)


def test_mock_records_bark_and_beeps_off_the_calling_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify the mock adapter records bark and beeps in the background."""
    threads: list[str] = []
    monkeypatch.setattr(
        robot_adapter,
        "play_bark_beep",
        lambda: threads.append(threading.current_thread().name),
    )
    robot = robot_adapter.LocalMockRobotAdapter()

    assert robot.bark().status == "acknowledged"
    assert robot.bark_thread is not None
    robot.bark_thread.join(timeout=2.0)

    assert threads == ["mock-bark"]
    assert [cmd.action for cmd in robot.command_history] == ["bark"]


def test_bark_beep_falls_and_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify two falling beeps, and that a broken speaker is only logged."""
    tones: list[int] = []
    fake = SimpleNamespace(Beep=lambda hz, ms: tones.append(hz))
    monkeypatch.setattr(robot_adapter, "winsound", fake)
    robot_adapter.play_bark_beep()
    assert len(tones) == 2 and tones[0] > tones[1]

    def broken(hz: int, ms: int) -> None:
        raise RuntimeError("no audio device")

    fake.Beep = broken
    robot_adapter.play_bark_beep()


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
    """Verify tools/bark_test.py uses the mock by default and waits for the beeps."""
    finished: list[bool] = []

    def slow_beep() -> None:
        time.sleep(0.1)
        finished.append(True)

    monkeypatch.setattr(robot_adapter, "play_bark_beep", slow_beep)
    monkeypatch.setenv("ROBOT_BACKEND", "udp")

    assert bark_test.main([]) == 0
    assert finished == [True]


def load_firmware(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Load the dog firmware with empty Hiwonder stand-ins and return its globals."""
    fakes = {
        "network": {},
        "Hiwonder": {},
        "HW_MechDog": {"MechDog": None},
        "Hiwonder_IIC": {},
    }
    for name, attributes in fakes.items():
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(**attributes))
    script = WAAKHOND_DIR / "esp32" / "main.py"
    return runpy.run_path(str(script))["execute_command"].__globals__


def test_firmware_bark(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BARK plays two short falling woofs on the buzzer."""
    firmware = load_firmware(monkeypatch)
    tones: list[tuple[int, int]] = []
    beep = SimpleNamespace(playTone=lambda hz, ms, flag: tones.append((hz, ms)))

    reply = firmware["execute_command"]("BARK", None, beep, firmware["ServerState"]())

    assert reply == ("OK:BARK", True)
    assert [hz for hz, _ in tones] == [600, 450, 300] * 2
    # Stays under 1 s even if playTone blocks on top of the sleeps.
    assert sum(ms for _, ms in tones) * 2 + firmware["BARK_PAUSE_MS"] < 1000
