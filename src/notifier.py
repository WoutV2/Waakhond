"""Discord Webhook notifier with JPEG snapshot upload and retry/backoff."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
import requests
from pydantic import BaseModel
from src.models import DiscordDeliveryStatus, IncidentRecord, RiskLevel

RISK_COLORS: dict[RiskLevel, int] = {
    "laag": 0x2ECC71,
    "middel": 0xF39C12,
    "hoog": 0xE74C3C,
}


class NotificationResult(BaseModel):
    """Outcome of attempting to deliver an alert to Discord."""

    status: DiscordDeliveryStatus
    detail: str
    attempts: int


class DiscordNotifier:
    """Sends Waakhond incident reports and JPEG snapshots to a Discord Webhook."""

    def __init__(
        self,
        webhook_url: str = "",
        post_func: Callable[..., Any] = requests.post,
        sleep_func: Callable[[float], None] = time.sleep,
        max_attempts: int = 3,
        backoff_seconds: tuple[float, ...] = (1.0, 2.0),
        timeout_seconds: float = 10.0,
    ) -> None:
        self.webhook_url = webhook_url.strip()
        self._post_func = post_func
        self._sleep_func = sleep_func
        self.max_attempts = max(1, max_attempts)
        self.backoff_seconds = backoff_seconds or (1.0,)
        self.timeout_seconds = timeout_seconds

    def _build_payload_json(
        self,
        record: IncidentRecord,
        image_filename: str,
    ) -> str:
        """Create the Discord embed payload referencing the attached snapshot file."""
        color = RISK_COLORS.get(record.risk_level, 0xF39C12)
        title = (
            "🚨 URGENT Beveiligingsincident (Risico: HOOG)"
            if record.risk_level == "hoog"
            else f"Beveiligingsincident (Risico: {record.risk_level.upper()})"
        )
        fields: list[dict[str, object]] = [
            {
                "name": "Trigger",
                "value": f"{record.trigger_reason} ({record.change_ratio * 100:.1f}% beeld)",
                "inline": True,
            },
            {
                "name": "Categorie",
                "value": record.scene_category,
                "inline": True,
            },
            {
                "name": "Analysetijd",
                "value": f"{record.latency_seconds:.2f}s",
                "inline": True,
            },
        ]
        if record.observed_objects:
            fields.append(
                {
                    "name": "Voorwerpen",
                    "value": ", ".join(record.observed_objects[:6]),
                    "inline": True,
                }
            )
        if record.escalated_from is not None:
            fields.append(
                {
                    "name": "Escalatie",
                    "value": f"{record.escalated_from} → {record.risk_level}",
                    "inline": True,
                }
            )

        payload = {
            "username": "MechDog Waakhond",
            "content": f"**Waakhond Melding** — {record.report_nl}",
            "embeds": [
                {
                    "title": title,
                    "description": record.report_nl,
                    "color": color,
                    "fields": fields,
                    "image": {"url": f"attachment://{image_filename}"},
                    "timestamp": record.timestamp.isoformat(),
                }
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    def _post_once(
        self,
        payload_json: str,
        image_name: str,
        image_bytes: bytes,
    ) -> tuple[bool, bool, str]:
        """Attempt one multipart webhook POST; returns `(sent, retryable, detail)`."""
        try:
            response = self._post_func(
                self.webhook_url,
                data={"payload_json": payload_json},
                files={"file": (image_name, image_bytes, "image/jpeg")},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as error:
            return False, True, str(error)

        status_code = int(getattr(response, "status_code", 200))
        detail = f"HTTP {status_code}"
        if 200 <= status_code < 300:
            return True, False, detail

        retryable = status_code == 429 or status_code >= 500
        return False, retryable, detail

    def send_alert(
        self,
        record: IncidentRecord,
        image_path: Path,
    ) -> NotificationResult:
        """Upload the incident report and JPEG snapshot, or run dry-run if unconfigured."""
        if not self.webhook_url:
            print(f"[DISCORD] Dry-run (geen webhook ingesteld): {record.report_nl}")
            return NotificationResult(
                status="dry_run",
                detail="DISCORD_WEBHOOK_URL is empty; logged locally",
                attempts=0,
            )

        try:
            image_bytes = image_path.read_bytes()
        except OSError as error:
            print(f"[DISCORD] Kon snapshot niet lezen ({image_path}): {error}")
            return NotificationResult(
                status="failed",
                detail=str(error),
                attempts=0,
            )

        payload_json = self._build_payload_json(record, image_path.name)
        last_error = "Unknown error"

        for attempt in range(1, self.max_attempts + 1):
            sent, retryable, detail = self._post_once(
                payload_json,
                image_path.name,
                image_bytes,
            )
            if sent:
                print(f"[DISCORD] Alert verzonden ({detail}, poging {attempt})")
                return NotificationResult(
                    status="sent",
                    detail=detail,
                    attempts=attempt,
                )

            last_error = detail
            if not retryable:
                print(f"[DISCORD] Niet-herstelbare fout: {last_error}")
                return NotificationResult(
                    status="failed",
                    detail=last_error,
                    attempts=attempt,
                )

            print(f"[DISCORD] Poging {attempt}/{self.max_attempts} mislukt: {last_error}")
            if attempt < self.max_attempts:
                delay = self.backoff_seconds[
                    min(attempt - 1, len(self.backoff_seconds) - 1)
                ]
                self._sleep_func(delay)

        return NotificationResult(
            status="failed",
            detail=last_error,
            attempts=self.max_attempts,
        )


def _resolve_test_image(image_arg: Path | None, snapshots_dir: Path) -> Path | None:
    """Return `--image` when given, or the newest JPEG snapshot in `snapshots_dir`."""
    if image_arg is not None:
        return image_arg
    if not snapshots_dir.is_dir():
        return None
    candidates = sorted(
        snapshots_dir.glob("*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def main(argv: list[str] | None = None) -> None:
    """Send a standalone test alert to the configured Discord webhook."""
    parser = argparse.ArgumentParser(
        description="Send a test Discord webhook alert with a snapshot JPEG."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to a JPEG image (defaults to newest *.jpg in data/snapshots/).",
    )
    parser.add_argument(
        "--description",
        type=str,
        default="Test alert from the MechDog",
        help="Alert description text to include in the Discord message.",
    )
    args = parser.parse_args(argv)

    from src.config import load_config

    config = load_config()
    image_path = _resolve_test_image(args.image, config.snapshots_dir)
    if image_path is None:
        print(
            f"[DISCORD] Geen testafbeelding gevonden in {config.snapshots_dir}. "
            "Geef --image <pad> mee."
        )
        sys.exit(1)

    record = IncidentRecord(
        trigger_reason="manual_test",
        change_ratio=0.0,
        description_nl=args.description,
        risk_level="laag",
        report_nl=args.description,
        latency_seconds=0.0,
        image_path=str(image_path),
        discord_status="dry_run",
    )
    result = DiscordNotifier(webhook_url=config.discord_webhook_url).send_alert(
        record,
        image_path,
    )
    print(f"Discord status: {result.status} ({result.detail})")
    if result.status == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
