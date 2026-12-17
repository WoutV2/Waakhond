"""Discord Webhook notifier with JPEG snapshot upload and retry/backoff."""
from __future__ import annotations

import json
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
        payload = {
            "username": "MechDog Waakhond",
            "content": f"**Waakhond Melding** — {record.report_nl}",
            "embeds": [
                {
                    "title": f"Beveiligingsincident (Risico: {record.risk_level.upper()})",
                    "description": record.report_nl,
                    "color": color,
                    "fields": [
                        {
                            "name": "Trigger",
                            "value": f"{record.trigger_reason} ({record.change_ratio * 100:.1f}% beeld)",
                            "inline": True,
                        },
                        {
                            "name": "Analysetijd",
                            "value": f"{record.latency_seconds:.2f}s",
                            "inline": True,
                        },
                    ],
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
