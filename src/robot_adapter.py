"""Swappable robot adapters: LocalMock, AMQP LavinMQ, and ESP32 UDP."""
from __future__ import annotations

import socket
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
import pika
import pika.exceptions
from pika.adapters.blocking_connection import BlockingChannel
from src.config import DEFAULT_BARK_SOUND_PATH, WAAKHOND_DIR, WatchdogConfig
from src.models import (
    MOVEMENT_ACTIONS,
    WatchdogAction,
    WatchdogCommand,
    WatchdogStatus,
)

try:
    import winsound
except ImportError:
    winsound = None


def play_alarm_beep() -> None:
    """Play a short audible beep on Windows for live local demos."""
    if winsound is None:
        return
    try:
        winsound.Beep(880, 180)
    except (RuntimeError, OSError) as error:
        print(f"[ROBOT-MOCK] Alarm beep unavailable: {error}")


def _play_mp3(sound_path: Path) -> None:
    """Play an MP3 to the end with the built-in Windows winmm MCI API."""
    import ctypes

    def send(command: str) -> None:
        error = ctypes.windll.winmm.mciSendStringW(command, None, 0, None)
        if error:
            raise OSError(f"MCI error {error}: {command}")

    alias = f"bark_{time.monotonic_ns()}"
    send(f'open "{sound_path}" type mpegvideo alias {alias}')
    try:
        send(f"play {alias} wait")
    finally:
        send(f"close {alias}")


def play_bark_sound(sound_path: Path) -> None:
    """Play the bark sound, falling back to a beep. Never raises."""
    if winsound is None:
        print("[ROBOT-MOCK] Woef! (geluid alleen op Windows)")
        return
    try:
        if not sound_path.is_file():
            raise OSError(f"Bark sound not found: {sound_path}")
        _play_mp3(sound_path)
    except Exception as error:
        print(f"[ROBOT-MOCK] Bark sound unavailable: {error}")
        play_alarm_beep()


def declare_amqp_queues(
    channel: BlockingChannel,
    command_queue: str,
    status_queue: str,
) -> None:
    """Declare the durable Waakhond command and status queues on `channel`."""
    channel.queue_declare(
        queue=command_queue,
        durable=True,
        arguments={"x-message-ttl": 10000, "x-max-length": 1},
    )
    channel.queue_declare(
        queue=status_queue,
        durable=True,
        arguments={"x-message-ttl": 30000, "x-max-length": 100},
    )


class BaseRobotAdapter(ABC):
    """Abstract robot interface used by the Waakhond patrol and alert loops."""

    @abstractmethod
    def move_forward(self, duration_s: float) -> WatchdogStatus:
        """Drive the robot forward for `duration_s` seconds."""

    @abstractmethod
    def move_backward(self, duration_s: float) -> WatchdogStatus:
        """Drive the robot backward for `duration_s` seconds."""

    @abstractmethod
    def turn_left(self, duration_s: float) -> WatchdogStatus:
        """Turn the robot left for `duration_s` seconds."""

    @abstractmethod
    def turn_right(self, duration_s: float) -> WatchdogStatus:
        """Turn the robot right for `duration_s` seconds."""

    @abstractmethod
    def stop(self) -> WatchdogStatus:
        """Immediately halt all robot movement."""

    @abstractmethod
    def sit(self) -> WatchdogStatus:
        """Have the robot sit down to watch its surroundings."""

    @abstractmethod
    def stand(self) -> WatchdogStatus:
        """Have the robot stand up before resuming its patrol path."""

    @abstractmethod
    def activate_alarm(self) -> WatchdogStatus:
        """Trigger the robot's light/sound alarm."""

    @abstractmethod
    def clear_alarm(self) -> WatchdogStatus:
        """Deactivate the robot's alarm after an incident cooldown."""

    @abstractmethod
    def bark(self) -> WatchdogStatus:
        """Have the robot bark once."""

    @abstractmethod
    def read_distance_cm(self) -> float | None:
        """Read the front ultrasonic obstacle distance in centimeters."""

    @abstractmethod
    def close(self) -> None:
        """Release any open network or broker connections."""


class LocalMockRobotAdapter(BaseRobotAdapter):
    """Zero-Docker local MockRobot for instant demos and offline unit tests."""

    def __init__(
        self,
        robot_id: str = "01",
        enable_beep: bool = True,
        simulate_delay: bool = True,
        distance_sequence: list[float] | None = None,
        bark_sound_path: Path = WAAKHOND_DIR / DEFAULT_BARK_SOUND_PATH,
    ) -> None:
        self.robot_id = robot_id
        self.enable_beep = enable_beep
        self.simulate_delay = simulate_delay
        self.bark_sound_path = bark_sound_path
        self.bark_thread: threading.Thread | None = None
        self._distance_sequence = distance_sequence
        self._distance_index = 0
        self._lock = threading.Lock()
        self.alarm_active = False
        self.pose = "standing"
        self.command_history: list[WatchdogCommand] = []

    def _record_and_ack(
        self,
        action: WatchdogAction,
        duration_s: float | None = None,
        detail: str = "",
        distance_cm: float | None = None,
    ) -> WatchdogStatus:
        """Build and record a WatchdogCommand and return an acknowledged status."""
        command = WatchdogCommand(
            robot_id=self.robot_id,
            action=action,
            duration_s=duration_s,
        )
        with self._lock:
            self.command_history.append(command)
        return WatchdogStatus(
            command_id=command.command_id,
            robot_id=self.robot_id,
            status="acknowledged",
            detail=detail,
            distance_cm=distance_cm,
        )

    def _execute_movement(
        self,
        action: WatchdogAction,
        duration_s: float,
    ) -> WatchdogStatus:
        """Simulate a timed movement command and record an acknowledgment."""
        print(f"[ROBOT-MOCK] {action.upper()} ({duration_s:.2f}s)")
        if self.simulate_delay:
            time.sleep(duration_s)
        return self._record_and_ack(action, duration_s, f"Mock {action} complete")

    def move_forward(self, duration_s: float) -> WatchdogStatus:
        """Simulate walking forward for `duration_s` seconds."""
        return self._execute_movement("forward", duration_s)

    def move_backward(self, duration_s: float) -> WatchdogStatus:
        """Simulate walking backward for `duration_s` seconds."""
        return self._execute_movement("backward", duration_s)

    def turn_left(self, duration_s: float) -> WatchdogStatus:
        """Simulate turning left for `duration_s` seconds."""
        return self._execute_movement("turn_left", duration_s)

    def turn_right(self, duration_s: float) -> WatchdogStatus:
        """Simulate turning right for `duration_s` seconds."""
        return self._execute_movement("turn_right", duration_s)

    def stop(self) -> WatchdogStatus:
        """Simulate halting all motion."""
        print("[ROBOT-MOCK] STOP")
        return self._record_and_ack("stop", None, "Mock stop complete")

    def sit(self) -> WatchdogStatus:
        """Simulate sitting down in stationary watch posture."""
        with self._lock:
            self.pose = "sitting"
        print("[ROBOT-MOCK] SIT (zitten & rondkijken)")
        return self._record_and_ack("sit", None, "Mock sit complete")

    def stand(self) -> WatchdogStatus:
        """Simulate standing up to resume walking."""
        with self._lock:
            self.pose = "standing"
        print("[ROBOT-MOCK] STAND (klaar om verder te lopen)")
        return self._record_and_ack("stand", None, "Mock stand complete")

    def activate_alarm(self) -> WatchdogStatus:
        """Simulate activating the robot's light/sound alarm."""
        with self._lock:
            self.alarm_active = True
        print("[ROBOT-MOCK] ALARM ACTIVATED (light + sound)")
        if self.enable_beep:
            play_alarm_beep()
        return self._record_and_ack("alarm", None, "Mock alarm activated")

    def clear_alarm(self) -> WatchdogStatus:
        """Simulate clearing the robot's alarm."""
        with self._lock:
            self.alarm_active = False
        print("[ROBOT-MOCK] ALARM CLEARED")
        return self._record_and_ack("clear_alarm", None, "Mock alarm cleared")

    def bark(self) -> WatchdogStatus:
        """Simulate a bark, playing the sound in the background."""
        print("[ROBOT-MOCK] BARK (woef!)")
        if self.enable_beep:
            self.bark_thread = threading.Thread(
                target=play_bark_sound,
                args=(self.bark_sound_path,),
                name="mock-bark",
                daemon=True,
            )
            self.bark_thread.start()
        return self._record_and_ack("bark", None, "Mock bark")

    def read_distance_cm(self) -> float | None:
        """Return the next scripted or simulated ultrasonic distance in centimeters."""
        with self._lock:
            if self._distance_sequence:
                distance = self._distance_sequence[
                    self._distance_index % len(self._distance_sequence)
                ]
                self._distance_index += 1
            else:
                # Simulate clear hallway most of the time, and an obstacle every 5th check.
                self._distance_index += 1
                distance = 22.0 if (self._distance_index % 5 == 0) else 120.0
        self._record_and_ack("distance", None, "Mock distance reading", distance_cm=distance)
        return distance

    def close(self) -> None:
        """Log closure of the local mock adapter."""
        print("[ROBOT-MOCK] Closed")


class AmqpRobotAdapter(BaseRobotAdapter):
    """AMQP adapter talking to `mock_robot.py` or a robot bridge via LavinMQ."""

    def __init__(
        self,
        amqp_url: str,
        robot_id: str,
        command_queue: str,
        status_queue: str,
        timeout_seconds: float = 8.0,
    ) -> None:
        self.amqp_url = amqp_url
        self.robot_id = robot_id
        self.command_queue = command_queue
        self.status_queue = status_queue
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()
        self._connection: pika.BlockingConnection | None = None
        self._channel: BlockingChannel | None = None

    def _ensure_channel(self) -> tuple[pika.BlockingConnection, BlockingChannel]:
        """Open or reuse a BlockingConnection and declare both durable queues."""
        if (
            self._connection is not None
            and self._connection.is_open
            and self._channel is not None
            and self._channel.is_open
        ):
            return self._connection, self._channel

        self._close_unlocked()
        connection = pika.BlockingConnection(pika.URLParameters(self.amqp_url))
        channel = connection.channel()
        declare_amqp_queues(channel, self.command_queue, self.status_queue)
        channel.confirm_delivery()
        self._connection = connection
        self._channel = channel
        return connection, channel

    def _close_unlocked(self) -> None:
        """Close any active AMQP connection without acquiring `_lock`."""
        if self._connection is not None:
            try:
                if self._connection.is_open:
                    self._connection.close()
            except Exception as error:
                print(f"[ROBOT-AMQP] Warning while closing connection: {error}")
        self._connection = None
        self._channel = None

    def _wait_for_status(
        self,
        connection: pika.BlockingConnection,
        channel: BlockingChannel,
        command_id: str,
    ) -> WatchdogStatus:
        """Poll the status queue until the matching `command_id` reply arrives or times out."""
        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            method, _, body = channel.basic_get(
                queue=self.status_queue,
                auto_ack=False,
            )
            if method is not None:
                channel.basic_ack(method.delivery_tag)
                try:
                    status = WatchdogStatus.model_validate_json(body)
                except ValueError as error:
                    print(f"[ROBOT-AMQP] Ignoring malformed status message: {error}")
                    continue
                if status.command_id == command_id and status.robot_id == self.robot_id:
                    return status
            connection.process_data_events(time_limit=0.05)

        return WatchdogStatus(
            command_id=command_id,
            robot_id=self.robot_id,
            status="unknown",
            detail="AMQP status timeout",
        )

    def _send_command(
        self,
        action: WatchdogAction,
        duration_s: float | None = None,
    ) -> WatchdogStatus:
        """Send one command over AMQP with automatic single-retry reconnect on drop."""
        command = WatchdogCommand(
            robot_id=self.robot_id,
            action=action,
            duration_s=duration_s,
        )
        last_error = "AMQP send failed"
        with self._lock:
            for attempt in range(2):
                try:
                    connection, channel = self._ensure_channel()
                    channel.basic_publish(
                        exchange="",
                        routing_key=self.command_queue,
                        mandatory=True,
                        body=command.model_dump_json().encode("utf-8"),
                        properties=pika.BasicProperties(
                            content_type="application/json",
                            delivery_mode=2,
                        ),
                    )
                    return self._wait_for_status(connection, channel, command.command_id)
                except (pika.exceptions.AMQPError, OSError) as error:
                    last_error = f"AMQP error: {error}"
                    print(f"[ROBOT-AMQP] Connection error (attempt {attempt + 1}): {error}")
                    self._close_unlocked()

        return WatchdogStatus(
            command_id=command.command_id,
            robot_id=self.robot_id,
            status="failed",
            detail=last_error,
        )

    def move_forward(self, duration_s: float) -> WatchdogStatus:
        """Send a forward movement command over AMQP."""
        return self._send_command("forward", duration_s)

    def move_backward(self, duration_s: float) -> WatchdogStatus:
        """Send a backward movement command over AMQP."""
        return self._send_command("backward", duration_s)

    def turn_left(self, duration_s: float) -> WatchdogStatus:
        """Send a left-turn command over AMQP."""
        return self._send_command("turn_left", duration_s)

    def turn_right(self, duration_s: float) -> WatchdogStatus:
        """Send a right-turn command over AMQP."""
        return self._send_command("turn_right", duration_s)

    def stop(self) -> WatchdogStatus:
        """Send an immediate stop command over AMQP."""
        return self._send_command("stop")

    def sit(self) -> WatchdogStatus:
        """Send a sit command over AMQP."""
        return self._send_command("sit")

    def stand(self) -> WatchdogStatus:
        """Send a stand command over AMQP."""
        return self._send_command("stand")

    def activate_alarm(self) -> WatchdogStatus:
        """Send an alarm activation command over AMQP."""
        return self._send_command("alarm")

    def clear_alarm(self) -> WatchdogStatus:
        """Send an alarm clear command over AMQP."""
        return self._send_command("clear_alarm")

    def bark(self) -> WatchdogStatus:
        """Send a bark command over AMQP."""
        return self._send_command("bark")

    def read_distance_cm(self) -> float | None:
        """Query ultrasonic distance over AMQP; None if the reading failed."""
        reply = self._send_command("distance")
        if reply.distance_cm is not None:
            return reply.distance_cm
        return None

    def close(self) -> None:
        """Close any active AMQP broker connection."""
        with self._lock:
            self._close_unlocked()


def format_udp_command(command: WatchdogCommand) -> str:
    """Convert a WatchdogCommand into the ESP32 MicroPython UDP protocol string."""
    if command.action not in MOVEMENT_ACTIONS:
        return command.action.upper()
    return f"{command.action.upper()}:{command.duration_s}"


class UdpRobotAdapter(BaseRobotAdapter):
    """Direct UDP adapter for controlling the physical ESP32 MechDog."""

    def __init__(
        self,
        robot_id: str,
        robot_ip: str,
        robot_udp_port: int,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.robot_id = robot_id
        self.robot_ip = robot_ip
        self.robot_udp_port = robot_udp_port
        self.timeout_seconds = timeout_seconds
        self._lock = threading.Lock()

    def _parse_udp_reply(
        self,
        command_id: str,
        raw_response: bytes,
    ) -> WatchdogStatus:
        """Decode an ESP32 UDP reply packet into a typed WatchdogStatus."""
        reply = raw_response.decode("utf-8", errors="replace").strip().upper()
        distance_cm: float | None = None
        if reply.startswith("OK:DISTANCE:"):
            raw_value = reply.split(":", 2)[2]
            try:
                distance_cm = float(raw_value)
            except ValueError as error:
                print(f"[ROBOT-UDP] Invalid distance payload in '{reply}': {error}")

        if reply.startswith("OK"):
            return WatchdogStatus(
                command_id=command_id,
                robot_id=self.robot_id,
                status="acknowledged",
                detail=reply,
                distance_cm=distance_cm,
            )
        return WatchdogStatus(
            command_id=command_id,
            robot_id=self.robot_id,
            status="unknown",
            detail=reply[:80],
        )

    def _send_udp(
        self,
        action: WatchdogAction,
        duration_s: float | None = None,
    ) -> WatchdogStatus:
        """Send one UDP packet to the ESP32 and parse its reply safely."""
        command = WatchdogCommand(
            robot_id=self.robot_id,
            action=action,
            duration_s=duration_s,
        )
        payload = format_udp_command(command).encode("utf-8")

        with self._lock:
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp_sock:
                    udp_sock.settimeout(self.timeout_seconds)
                    udp_sock.sendto(payload, (self.robot_ip, self.robot_udp_port))
                    response, sender = udp_sock.recvfrom(128)
            except socket.timeout:
                print("[ROBOT-UDP] Timeout waiting for ESP32 reply")
                return WatchdogStatus(
                    command_id=command.command_id,
                    robot_id=self.robot_id,
                    status="unknown",
                    detail="UDP timeout",
                )
            except OSError as error:
                print(f"[ROBOT-UDP] Socket error: {error}")
                return WatchdogStatus(
                    command_id=command.command_id,
                    robot_id=self.robot_id,
                    status="failed",
                    detail=f"UDP error: {error}",
                )

        if sender[0] != self.robot_ip or sender[1] != self.robot_udp_port:
            print(f"[ROBOT-UDP] Ignoring UDP reply from unexpected sender {sender}")
            return WatchdogStatus(
                command_id=command.command_id,
                robot_id=self.robot_id,
                status="unknown",
                detail="UDP reply from unexpected sender",
            )

        return self._parse_udp_reply(command.command_id, response)

    def move_forward(self, duration_s: float) -> WatchdogStatus:
        """Send a forward movement command over UDP."""
        return self._send_udp("forward", duration_s)

    def move_backward(self, duration_s: float) -> WatchdogStatus:
        """Send a backward movement command over UDP."""
        return self._send_udp("backward", duration_s)

    def turn_left(self, duration_s: float) -> WatchdogStatus:
        """Send a left-turn command over UDP."""
        return self._send_udp("turn_left", duration_s)

    def turn_right(self, duration_s: float) -> WatchdogStatus:
        """Send a right-turn command over UDP."""
        return self._send_udp("turn_right", duration_s)

    def stop(self) -> WatchdogStatus:
        """Send an immediate stop command over UDP."""
        return self._send_udp("stop")

    def sit(self) -> WatchdogStatus:
        """Send a sit command over UDP."""
        return self._send_udp("sit")

    def stand(self) -> WatchdogStatus:
        """Send a stand command over UDP."""
        return self._send_udp("stand")

    def activate_alarm(self) -> WatchdogStatus:
        """Send an alarm activation command over UDP."""
        return self._send_udp("alarm")

    def clear_alarm(self) -> WatchdogStatus:
        """Send an alarm clear command over UDP."""
        return self._send_udp("clear_alarm")

    def bark(self) -> WatchdogStatus:
        """Send a bark command over UDP."""
        return self._send_udp("bark")

    def read_distance_cm(self) -> float | None:
        """Query ultrasonic distance over UDP; None if the reading failed."""
        reply = self._send_udp("distance")
        if reply.distance_cm is not None:
            return reply.distance_cm
        print(f"[ROBOT-UDP] Geen afstand gemeten ({reply.detail})")
        return None

    def close(self) -> None:
        """No persistent UDP socket resources to release."""


def create_robot_adapter(config: WatchdogConfig) -> BaseRobotAdapter:
    """Instantiate the configured robot adapter (`mock`, `amqp`, or `udp`)."""
    backend = config.robot_backend.lower()
    if backend == "mock":
        return LocalMockRobotAdapter(
            robot_id=config.robot_id,
            enable_beep=config.mock_enable_beep,
            bark_sound_path=config.bark_sound_path,
        )
    if backend == "amqp":
        return AmqpRobotAdapter(
            amqp_url=config.amqp_url,
            robot_id=config.robot_id,
            command_queue=config.command_queue,
            status_queue=config.status_queue,
            timeout_seconds=config.status_timeout_seconds,
        )
    if backend == "udp":
        return UdpRobotAdapter(
            robot_id=config.robot_id,
            robot_ip=config.robot_ip,
            robot_udp_port=config.robot_udp_port,
            timeout_seconds=config.udp_timeout_seconds,
        )
    raise ValueError(f"Unsupported ROBOT_BACKEND: {config.robot_backend}")
