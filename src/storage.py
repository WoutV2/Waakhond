"""JSONL incident persistence and JPEG snapshot storage for Waakhond."""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from src.models import IncidentRecord


class IncidentStorage:
    """Thread-safe storage for incident JPEG snapshots and structured JSONL logs."""

    def __init__(self, incidents_file: Path, snapshots_dir: Path) -> None:
        self.incidents_file = incidents_file
        self.snapshots_dir = snapshots_dir
        self._lock = threading.Lock()

    def save_snapshot(
        self,
        frame: np.ndarray,
        incident_id: str,
        timestamp: datetime,
    ) -> Path:
        """Encode and save an incident frame as a JPEG file, returning its path."""
        stamp = timestamp.strftime("%Y%m%d_%H%M%S")
        short_id = incident_id.split("-")[0]
        filename = f"incident_{stamp}_{short_id}.jpg"
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise RuntimeError(f"Failed to encode {filename} to JPEG")

        output_path = self.snapshots_dir / filename
        jpeg_bytes = encoded.tobytes()

        with self._lock:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(jpeg_bytes)
        return output_path

    def save_incident(self, record: IncidentRecord) -> None:
        """Append one validated IncidentRecord line to `incidents.jsonl`."""
        line = record.model_dump_json() + "\n"
        with self._lock:
            self.incidents_file.parent.mkdir(parents=True, exist_ok=True)
            with self.incidents_file.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def load_incidents(self, limit: int | None = None) -> list[IncidentRecord]:
        """Load stored incidents newest-first, logging and skipping malformed lines."""
        with self._lock:
            if not self.incidents_file.exists():
                return []
            try:
                lines = self.incidents_file.read_text(encoding="utf-8").splitlines()
            except OSError as error:
                print(f"[STORAGE] Could not read {self.incidents_file}: {error}")
                return []

        records: list[IncidentRecord] = []
        for line_number, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                records.append(IncidentRecord.model_validate_json(stripped))
            except ValueError as error:
                print(
                    f"[STORAGE] Skipping malformed incident at "
                    f"{self.incidents_file.name}:{line_number}: {error}"
                )

        records.reverse()
        if limit is not None and limit >= 0:
            return records[:limit]
        return records


def send_operator_command(control_file: Path, command: str) -> None:
    """Leave an operator command for the running engine (a newer one replaces it)."""
    control_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = control_file.with_suffix(".tmp")
    temp_file.write_text(json.dumps({"command": command}), encoding="utf-8")
    temp_file.replace(control_file)


def take_operator_command(control_file: Path) -> str | None:
    """Return and remove the pending operator command, or None if there is none."""
    try:
        payload = json.loads(control_file.read_text(encoding="utf-8"))
        control_file.unlink()
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        print(f"[STORAGE] Kon operatorcommando niet lezen: {error}")
        control_file.unlink(missing_ok=True)
        return None
    return payload.get("command") if isinstance(payload, dict) else None
