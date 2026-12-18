"""Standalone AMQP MockRobot for Waakhond (runs alongside LavinMQ)."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import pika
from pika.adapters.blocking_connection import BlockingChannel
from pika.spec import Basic, BasicProperties

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.config import WatchdogConfig, load_config
from src.models import WatchdogCommand, WatchdogStatus
from src.robot_adapter import declare_amqp_queues


def declare_waakhond_queues(
    channel: BlockingChannel,
    config: WatchdogConfig,
) -> None:
    """Declare the two durable Waakhond command and status queues."""
    declare_amqp_queues(channel, config.command_queue, config.status_queue)


def validate_incoming_command(body: bytes, config: WatchdogConfig) -> WatchdogCommand:
    """Validate robot ID, timezone, freshness, and allowed actions."""
    command = WatchdogCommand.model_validate_json(body)
    if command.robot_id != config.robot_id:
        raise ValueError("Wrong robot ID")
    if command.created_at.tzinfo is None:
        raise ValueError("Timestamp must include a timezone")
    age = (datetime.now(timezone.utc) - command.created_at).total_seconds()
    if not -2 <= age <= config.command_max_age_seconds:
        raise ValueError("Expired or future-dated command")
    return command


def extract_command_id(body: bytes) -> str:
    """Extract `command_id` from raw JSON bytes even if full validation fails."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "invalid"
    if isinstance(payload, dict):
        raw_id = payload.get("command_id")
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip()
    return "invalid"


class MockRobotHandler:
    """Handles incoming AMQP WatchdogCommands with simulated motion and sensors."""

    def __init__(self, config: WatchdogConfig) -> None:
        self.config = config
        self._distance_calls = 0
        self.alarm_active = False

    def publish_reply(
        self,
        channel: BlockingChannel,
        delivery_tag: int,
        status: WatchdogStatus,
    ) -> None:
        """Publish a WatchdogStatus reply on the default AMQP exchange and ack command."""
        if not getattr(channel, "_delivery_confirmation", False):
            channel.confirm_delivery()
        channel.basic_publish(
            exchange="",
            routing_key=self.config.status_queue,
            mandatory=True,
            body=status.model_dump_json().encode("utf-8"),
            properties=pika.BasicProperties(
                content_type="application/json",
                delivery_mode=2,
            ),
        )
        channel.basic_ack(delivery_tag)

    def _simulate_action(self, command: WatchdogCommand) -> tuple[str, float | None]:
        """Simulate executing `command` and return `(detail, distance_cm)`."""
        if command.action == "alarm":
            self.alarm_active = True
            return "Mock alarm activated", None
        if command.action == "clear_alarm":
            self.alarm_active = False
            return "Mock alarm cleared", None
        if command.action == "bark":
            return "Mock bark complete", None
        if command.action == "sit":
            return "Mock sit complete", None
        if command.action == "stand":
            return "Mock stand complete", None
        if command.action == "distance":
            self._distance_calls += 1
            distance_cm = 22.0 if (self._distance_calls % 5 == 0) else 120.0
            return f"Mock distance {distance_cm:.1f} cm", distance_cm

        time.sleep(min(command.duration_s or 0.0, 0.5))
        return f"Mock {command.action} finished", None

    def on_command(
        self,
        channel: BlockingChannel,
        method: Basic.Deliver,
        properties: BasicProperties,
        body: bytes,
    ) -> None:
        """Process one AMQP command message and simulate ok/failed/timeout modes."""
        del properties
        delivery_tag = int(method.delivery_tag or 0)
        command_id = extract_command_id(body)
        try:
            command = validate_incoming_command(body, self.config)
        except ValueError as error:
            print(f"[MOCK-AMQP] Rejected command ({command_id}): {error}")
            reply = WatchdogStatus(
                command_id=command_id,
                robot_id=self.config.robot_id,
                status="rejected",
                detail=str(error),
            )
            self.publish_reply(channel, delivery_tag, reply)
            return

        print(f"[MOCK-AMQP] Received: {command.action} duration={command.duration_s}")
        if self.config.mock_mode == "timeout":
            channel.basic_ack(delivery_tag)
            print("[MOCK-AMQP] Simulated missing status (timeout mode)")
            return

        if self.config.mock_mode == "failed":
            reply = WatchdogStatus(
                command_id=command.command_id,
                robot_id=self.config.robot_id,
                status="failed",
                detail="Simulated actuator failure",
            )
            self.publish_reply(channel, delivery_tag, reply)
            return

        detail, distance_cm = self._simulate_action(command)
        reply = WatchdogStatus(
            command_id=command.command_id,
            robot_id=self.config.robot_id,
            status="acknowledged",
            detail=detail,
            distance_cm=distance_cm,
        )
        self.publish_reply(channel, delivery_tag, reply)


def main() -> None:
    """Connect to LavinMQ and consume Waakhond commands until Ctrl+C."""
    config = load_config()
    if config.mock_mode not in {"ok", "failed", "timeout"}:
        raise ValueError("MOCK_MODE must be ok, failed, or timeout")

    handler = MockRobotHandler(config)
    print(
        f"[MOCK-AMQP] Starting on {config.command_queue} "
        f"(MOCK_MODE={config.mock_mode})."
    )
    connection = pika.BlockingConnection(pika.URLParameters(config.amqp_url))
    try:
        channel = connection.channel()
        declare_waakhond_queues(channel, config)
        channel.confirm_delivery()
        channel.basic_qos(prefetch_count=1)
        channel.basic_consume(
            queue=config.command_queue,
            on_message_callback=handler.on_command,
            auto_ack=False,
        )
        try:
            channel.start_consuming()
        except KeyboardInterrupt:
            print("\n[MOCK-AMQP] Stopping consumer...")
            if channel.is_open:
                channel.stop_consuming()
    finally:
        if connection.is_open:
            connection.close()
        print("[MOCK-AMQP] Closed.")


if __name__ == "__main__":
    main()
