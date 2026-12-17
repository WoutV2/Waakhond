"""Offline unit tests for VlmAnalyzer privacy/format and DiscordNotifier retries."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path
import numpy as np
import requests
from src.models import IncidentRecord, VlmObservation
from src.notifier import DiscordNotifier
from src.vlm_analyzer import (
    PRIVACY_SYSTEM_PROMPT,
    USER_ANALYSIS_PROMPT,
    VlmAnalyzer,
    format_dutch_report,
)


class FakeOllamaClientSuccess:
    """Top-level stub simulating a valid Ollama Gemma 4 JSON response."""

    def __init__(self, json_content: str) -> None:
        self.json_content = json_content
        self.calls: list[dict[str, object]] = []

    def chat(self, **kwargs: object) -> dict[str, object]:
        """Record call parameters and return the configured JSON payload."""
        self.calls.append(kwargs)
        return {"message": {"content": self.json_content}}


class FakeOllamaClientError:
    """Top-level stub simulating an Ollama connection error or timeout."""

    def chat(self, **kwargs: object) -> dict[str, object]:
        """Simulate a timed-out Ollama chat request."""
        del kwargs
        raise TimeoutError("Ollama request timed out")


class FakeHttpResponse:
    """Top-level stub HTTP response object."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FlakyDiscordPost:
    """Top-level callable simulating transient failures before succeeding."""

    def __init__(self, outcomes: list[int | Exception]) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, url: str, **kwargs: object) -> FakeHttpResponse:
        """Pop the next scripted outcome, raising exceptions or returning HTTP status."""
        del url, kwargs
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return FakeHttpResponse(outcome)


def sample_incident(image_path: Path) -> IncidentRecord:
    """Build a valid IncidentRecord for Discord notification tests."""
    return IncidentRecord(
        trigger_reason="stationary_motion",
        change_ratio=0.14,
        description_nl="Persoon loopt voorbij met een rugzak",
        risk_level="middel",
        report_nl=(
            "Incident om 14:02. Persoon loopt voorbij met een rugzak. "
            "Risico: middel. De hond heeft het alarm geactiveerd en wacht op instructies."
        ),
        latency_seconds=1.25,
        image_path=str(image_path),
        discord_status="dry_run",
    )


def test_privacy_prompt_forbids_sensitive_attributes() -> None:
    """Verify the Dutch VLM system prompt explicitly forbids biometric/demographic profiling."""
    prompt_lower = PRIVACY_SYSTEM_PROMPT.lower()
    assert "gezichtsherkenning" in prompt_lower
    assert "huidskleur" in prompt_lower
    assert "leeftijd" in prompt_lower
    assert "afkomst" in prompt_lower or "etniciteit" in prompt_lower


def test_prompt_guards_against_false_person_reports() -> None:
    """Verify the prompt forbids reporting a person when only a door is visible."""
    assert "Een deur, deuropening, schaduw of voorwerp is geen persoon" in PRIVACY_SYSTEM_PROMPT
    assert "Iemand staat stil bij de deur" not in PRIVACY_SYSTEM_PROMPT
    assert "gedrag" not in USER_ANALYSIS_PROMPT


def test_dutch_report_matches_assignment_template() -> None:
    """Verify `format_dutch_report` matches the required Dutch incident template."""
    obs = VlmObservation(
        description_nl="Persoon blijft stilstaan bij de deur met een pakket",
        risk_level="hoog",
    )
    ts = datetime(2026, 12, 16, 14, 2, 0)
    report = format_dutch_report(obs, ts)
    assert report == (
        "Incident om 14:02. Persoon blijft stilstaan bij de deur met een pakket. "
        "Risico: hoog. De hond heeft het alarm geactiveerd en wacht op instructies."
    )


def test_vlm_analyzer_success_and_fallback() -> None:
    """Verify VlmAnalyzer parses valid Gemma 4 JSON and degrades safely on timeout."""
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    ts = datetime(2026, 12, 16, 14, 2, 0)

    good_client = FakeOllamaClientSuccess(
        '{"description_nl": "Beweging bij het bureau met een tas", "risk_level": "laag"}'
    )
    analyzer = VlmAnalyzer(model="gemma4:e4b", client=good_client)
    result = analyzer.analyze_frame(frame, ts)

    assert result.used_fallback is False
    assert result.observation.risk_level == "laag"
    assert "Incident om 14:02." in result.report_nl
    assert len(good_client.calls) == 1
    assert good_client.calls[0]["think"] is False

    failing_analyzer = VlmAnalyzer(model="gemma4:e4b", client=FakeOllamaClientError())
    fallback = failing_analyzer.analyze_frame(frame, ts)
    assert fallback.used_fallback is True
    assert fallback.observation.risk_level == "middel"
    assert "Incident om 14:02." in fallback.report_nl


def test_discord_notifier_dry_run_and_retry(
    tmp_path: Path,
    noop_sleep: Callable[[float], None],
) -> None:
    """Verify DiscordNotifier skips HTTP in dry-run mode and retries transient errors."""
    snapshot = tmp_path / "snap.jpg"
    snapshot.write_bytes(b"\xff\xd8\xff\xe0test-jpeg")
    record = sample_incident(snapshot)

    dry_notifier = DiscordNotifier(webhook_url="")
    dry_result = dry_notifier.send_alert(record, snapshot)
    assert dry_result.status == "dry_run"
    assert dry_result.attempts == 0

    flaky_post = FlakyDiscordPost(
        [
            requests.ConnectionError("temporary drop"),
            503,
            204,
        ]
    )
    retry_notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/fake/token",
        post_func=flaky_post,
        sleep_func=noop_sleep,
        max_attempts=3,
        backoff_seconds=(0.0, 0.0),
    )
    retry_result = retry_notifier.send_alert(record, snapshot)
    assert retry_result.status == "sent"
    assert retry_result.attempts == 3
    assert flaky_post.calls == 3


def test_vlm_dual_image_warmup_and_quiet_report() -> None:
    """Verify Before/After dual-image inference, keep_alive warmup, and quiet log report."""
    baseline = np.full((120, 160, 3), 50, dtype=np.uint8)
    current = np.full((120, 160, 3), 200, dtype=np.uint8)
    ts = datetime(2026, 12, 16, 14, 5, 0)

    client = FakeOllamaClientSuccess(
        '{"description_nl": "Er is geen persoon zichtbaar, alleen lichtverschuiving.", '
        '"risk_level": "laag", "is_relevant_incident": false, '
        '"scene_category": "licht_of_schaduw", "observed_objects": [], '
        '"change_summary_nl": "Algemene helderheid nam toe."}'
    )
    analyzer = VlmAnalyzer(
        model="gemma4:e4b",
        keep_alive="15m",
        send_baseline_image=True,
        client=client,
    )

    ok, status_label = analyzer.warmup()
    assert ok is True
    assert "warm" in status_label
    assert client.calls[0]["keep_alive"] == "15m"

    result = analyzer.analyze_frame(current, ts, baseline_frame=baseline)
    assert result.used_fallback is False
    assert result.observation.is_relevant_incident is False
    assert result.observation.scene_category == "licht_of_schaduw"
    assert len(client.calls[1]["messages"][1]["images"]) == 2  # type: ignore[index]

    quiet_obs = VlmObservation(description_nl="Persoon loopt rustig voorbij", risk_level="laag")
    quiet_report = format_dutch_report(quiet_obs, ts, alarm_activated=False)
    assert "Gelogd zonder alarm; waakhond blijft monitoren." in quiet_report

    failing = VlmAnalyzer(model="gemma4:e4b", client=FakeOllamaClientError())
    warm_ok, warm_status = failing.warmup()
    assert warm_ok is False
    assert "offline" in warm_status


def test_discord_notifier_includes_escalation_and_objects(
    tmp_path: Path,
    noop_sleep: Callable[[float], None],
) -> None:
    """Verify Discord embed includes Urgent header, Escalatie, Categorie, and Voorwerpen."""
    snapshot = tmp_path / "snap.jpg"
    snapshot.write_bytes(b"\xff\xd8\xff\xe0test-jpeg")

    captured_payloads: list[str] = []

    def fake_post(url: str, **kwargs: object) -> FakeHttpResponse:
        del url
        data = kwargs["data"]
        assert isinstance(data, dict)
        captured_payloads.append(str(data["payload_json"]))
        return FakeHttpResponse(204)

    record = IncidentRecord(
        trigger_reason="stationary_motion",
        change_ratio=0.22,
        description_nl="Persoon bij deur met rugzak en gereedschap",
        risk_level="hoog",
        report_nl="Incident om 14:10. Persoon bij deur. Risico: hoog.",
        latency_seconds=1.1,
        image_path=str(snapshot),
        discord_status="dry_run",
        scene_category="persoon",
        observed_objects=["rugzak", "gereedschap"],
        escalated_from="middel",
    )
    notifier = DiscordNotifier(
        webhook_url="https://discord.com/api/webhooks/fake/token",
        post_func=fake_post,
        sleep_func=noop_sleep,
    )
    res = notifier.send_alert(record, snapshot)
    assert res.status == "sent"
    assert len(captured_payloads) == 1
    assert "URGENT" in captured_payloads[0]
    assert "Escalatie" in captured_payloads[0]
    assert "rugzak, gereedschap" in captured_payloads[0]
