"""JSONL incident persistence and JPEG snapshot storage for Waakhond."""
from __future__ import annotations

import os
import threading
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from src.models import IncidentRecord, IncidentStatus, OperatorCommand


class IncidentStorage:
    """Thread-safe storage for incident JPEG snapshots and structured JSONL logs."""

    def __init__(self, incidents_file: Path, snapshots_dir: Path) -> None:
        self.incidents_file = incidents_file
        self.snapshots_dir = snapshots_dir
        self._lock = threading.Lock()

    def _save_jpeg(
        self,
        frame: np.ndarray,
        filename: str,
        quality: int = 90,
    ) -> Path:
        """Encode `frame` as JPEG and write it into `snapshots_dir`."""
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise RuntimeError(f"Failed to encode {filename} to JPEG")

        output_path = self.snapshots_dir / filename
        jpeg_bytes = encoded.tobytes()

        with self._lock:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(jpeg_bytes)
        return output_path

    def save_snapshot(
        self,
        frame: np.ndarray,
        incident_id: str,
        timestamp: datetime,
    ) -> Path:
        """Encode and save an incident frame as a JPEG file, returning its path."""
        stamp = timestamp.strftime("%Y%m%d_%H%M%S")
        short_id = incident_id.split("-")[0]
        return self._save_jpeg(frame, f"incident_{stamp}_{short_id}.jpg", quality=90)

    def save_baseline_snapshot(
        self,
        frame: np.ndarray,
        incident_id: str,
        timestamp: datetime,
    ) -> Path:
        """Encode and save the baseline ('before') frame for Before/After comparison."""
        stamp = timestamp.strftime("%Y%m%d_%H%M%S")
        short_id = incident_id.split("-")[0]
        return self._save_jpeg(frame, f"baseline_{stamp}_{short_id}.jpg", quality=85)

    def save_annotated_snapshot(
        self,
        frame: np.ndarray,
        incident_id: str,
        timestamp: datetime,
    ) -> Path:
        """Encode and save an incident snapshot overlaid with detection bounding boxes."""
        stamp = timestamp.strftime("%Y%m%d_%H%M%S")
        short_id = incident_id.split("-")[0]
        return self._save_jpeg(frame, f"annotated_{stamp}_{short_id}.jpg", quality=90)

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

    def update_incident(
        self,
        incident_id: str,
        *,
        status: IncidentStatus | None = None,
        increment_duplicates: bool = False,
    ) -> bool:
        """Atomically update an existing incident record in `incidents.jsonl`."""
        with self._lock:
            if not self.incidents_file.exists():
                return False
            try:
                raw_lines = self.incidents_file.read_text(encoding="utf-8").splitlines()
            except OSError as error:
                print(f"[STORAGE] Could not read {self.incidents_file} for update: {error}")
                return False

            updated_lines: list[str] = []
            matched = False
            for raw_line in raw_lines:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    record = IncidentRecord.model_validate_json(stripped)
                except ValueError:
                    updated_lines.append(stripped)
                    continue

                if record.incident_id == incident_id:
                    updates: dict[str, object] = {}
                    if status is not None:
                        updates["status"] = status
                    if increment_duplicates:
                        updates["suppressed_duplicates"] = record.suppressed_duplicates + 1
                    if updates:
                        record = record.model_copy(update=updates)
                    matched = True

                updated_lines.append(record.model_dump_json())

            if not matched:
                return False

            payload = "\n".join(updated_lines) + "\n"
            temp_file = self.incidents_file.with_suffix(".jsonl.tmp")
            try:
                temp_file.write_text(payload, encoding="utf-8")
                os.replace(temp_file, self.incidents_file)
                return True
            except OSError as error:
                print(f"[STORAGE] Failed to update {self.incidents_file}: {error}")
                return False


class OperatorControlChannel:
    """File-backed IPC channel passing operator commands from dashboard to engine."""

    def __init__(self, control_file: Path) -> None:
        self.control_file = control_file
        self._lock = threading.Lock()

    def send_command(self, command: OperatorCommand) -> None:
        """Atomically write an operator command for the running engine to pick up."""
        payload = command.model_dump_json(indent=2)
        with self._lock:
            self.control_file.parent.mkdir(parents=True, exist_ok=True)
            temp_file = self.control_file.with_suffix(".json.tmp")
            temp_file.write_text(payload, encoding="utf-8")
            os.replace(temp_file, self.control_file)

    def consume_command(self) -> OperatorCommand | None:
        """Read and delete the pending operator command, or return None if absent."""
        with self._lock:
            if not self.control_file.exists():
                return None
            try:
                raw_text = self.control_file.read_text(encoding="utf-8")
                self.control_file.unlink(missing_ok=True)
            except OSError:
                return None

        try:
            return OperatorCommand.model_validate_json(raw_text)
        except ValueError as error:
            print(f"[CONTROL] Ignoring invalid operator command: {error}")
            return None
