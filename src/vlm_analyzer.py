"""Local Ollama Gemma 4 Vision Language Model analyzer with Dutch privacy prompt."""
from __future__ import annotations

from datetime import datetime
from typing import Any
import cv2
import numpy as np
import ollama
from pydantic import BaseModel
from src.models import VlmObservation

PRIVACY_SYSTEM_PROMPT = (
    "Je bent de AI-analysemodule van een beveiligingswaakhond (robot). "
    "Beschrijf in het Nederlands uitsluitend waarneembaar gedrag, houding en voorwerpen "
    "in de afbeelding.\n\n"
    "STRENGE PRIVACY- EN ETHISCHE REGELS:\n"
    "- Doe GEEN gezichtsherkenning en noem geen identiteit of naam.\n"
    "- Vermeld GEEN huidskleur, ras, afkomst of etniciteit.\n"
    "- Vermeld GEEN geschatte leeftijd of geslacht.\n"
    "- Houd `description_nl` kort en feitelijk (1 tot 2 zinnen).\n"
    "- Kies `risk_level` uit exact één van: `laag`, `middel`, `hoog`:\n"
    "  * `laag`: onschuldige beweging of iemand die rustig voorbijloopt zonder verdachte voorwerpen.\n"
    "  * `middel`: onbekend persoon blijft stilstaan, kijkt rond of heeft een onduidelijk voorwerp vast.\n"
    "  * `hoog`: dreigend gedrag of een duidelijk gevaarlijk voorwerp (zoals een mes, wapen of inbraakgereedschap).\n"
    "- Meld alleen een persoon als er duidelijk een mens (gezicht, hoofd of lichaam) zichtbaar is. "
    "Een deur, deuropening, schaduw of voorwerp is geen persoon. Zie je niemand, "
    "beschrijf dan alleen de omgeving en kies `laag`.\n\n"
    "AANVULLENDE CLASSIFICATIEREGELS:\n"
    "- Houd `change_summary_nl` kort en feitelijk (1 tot 2 zinnen).\n"
    "- `is_relevant_incident`: zet op `false` als er GEEN persoon, dier of nieuw relevant voorwerp "
    "zichtbaar is (bijvoorbeeld: lege kamer, alleen een deur/deuropening, lichtflikkering, "
    "auto-exposure verschuiving, schaduw, volledig zwart of overbelicht beeld, of alleen statische "
    "achtergrondobjecten zoals een muur of brandblusser). Zet op `true` zodra een persoon, dier of "
    "nieuw/verplaatst voorwerp zichtbaar is.\n"
    "- `scene_category`: kies één van `persoon`, `voorwerp`, `dier`, `licht_of_schaduw`, "
    "`lege_ruimte`, `onduidelijk`.\n"
    "- `observed_objects`: lijst met korte Nederlandse namen van zichtbare relevante voorwerpen "
    "(bijv. `[\"rugzak\", \"doos\"]`), of `[]` als er niets specifieks is.\n"
    "- Antwoord uitsluitend als geldig JSON volgens het gevraagde schema."
)

USER_ANALYSIS_PROMPT = (
    "Beschrijf wat er zichtbaar is op deze camerabeeld-snapshot, ook aan de randen van het beeld, "
    "bepaal of het een echt relevant incident is (`is_relevant_incident`), en bepaal het risiconiveau. "
    "Er kan een persoon (gedeeltelijk) in beeld zijn, maar vaak is de ruimte leeg."
)

DUAL_IMAGE_ANALYSIS_PROMPT = (
    "Je krijgt twee beelden uit dezelfde camera terwijl de waakhond stilstond:\n"
    "- Afbeelding 1 (VOOR): de rustige referentiesituatie.\n"
    "- Afbeelding 2 (NA): het moment waarop beweging/verandering werd gedetecteerd.\n\n"
    "Vergelijk VOOR met NA. Beschrijf in `description_nl` en `change_summary_nl` wat er "
    "daadwerkelijk nieuw is verschenen of veranderd (negeer vaste achtergrondobjecten die al in VOOR stonden). "
    "Als er alleen licht/belichting is veranderd of de ruimte in NA leeg is, zet `is_relevant_incident` op `false`."
)


class VlmAnalysisResult(BaseModel):
    """Combined structured observation, formatted Dutch report, and fallback flag."""

    observation: VlmObservation
    report_nl: str
    used_fallback: bool = False
    error_detail: str = ""


def encode_frame_for_vlm(
    frame: np.ndarray,
    max_width: int = 640,
    jpeg_quality: int = 80,
) -> bytes:
    """Downscale a frame to max `max_width` and encode as JPEG bytes for fast VLM inference."""
    height, width = frame.shape[:2]
    resized = frame
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_height = max(1, int(height * scale))
        resized = cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)

    ok, encoded = cv2.imencode(
        ".jpg",
        resized,
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality],
    )
    if not ok:
        raise RuntimeError("Could not JPEG-encode frame for VLM analysis")
    return encoded.tobytes()


def format_dutch_report(
    observation: VlmObservation,
    timestamp: datetime,
    alarm_activated: bool = True,
) -> str:
    """Format the VLM observation into the assignment Dutch alert or quiet-log template."""
    local_time = timestamp.astimezone() if timestamp.tzinfo is not None else timestamp
    hh_mm = local_time.strftime("%H:%M")
    description = observation.description_nl.strip()
    sentence = description if description.endswith((".", "!", "?")) else f"{description}."

    tail = (
        "De hond heeft het alarm geactiveerd en wacht op instructies."
        if alarm_activated
        else "Gelogd zonder alarm; waakhond blijft monitoren."
    )
    return (
        f"Incident om {hh_mm}. {sentence} "
        f"Risico: {observation.risk_level}. "
        f"{tail}"
    )


def extract_message_content(response: Any) -> str:
    """Extract raw text content from either a dict-like or object-like Ollama response."""
    message = (
        response.get("message")
        if isinstance(response, dict)
        else getattr(response, "message", None)
    )
    if message is None:
        return ""
    content = (
        message.get("content", "")
        if isinstance(message, dict)
        else getattr(message, "content", "")
    )
    return "" if content is None else str(content)


class VlmAnalyzer:
    """Runs privacy-compliant scene analysis against local Ollama (Gemma 4)."""

    def __init__(
        self,
        model: str = "gemma4:e4b",
        host: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 20.0,
        think: bool = False,
        keep_alive: str = "15m",
        send_baseline_image: bool = True,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.host = host
        self.timeout_seconds = timeout_seconds
        self.think = think
        self.keep_alive = keep_alive
        self.send_baseline_image = send_baseline_image
        self._client = (
            client
            if client is not None
            else ollama.Client(host=host, timeout=timeout_seconds)
        )

    def _invoke_chat(self, chat_kwargs: dict[str, Any]) -> Any:
        """Invoke Ollama chat, gracefully stripping optional kwargs unsupported by older clients."""
        attempt_kwargs = dict(chat_kwargs)
        attempt_kwargs["think"] = self.think
        if self.keep_alive:
            attempt_kwargs["keep_alive"] = self.keep_alive

        for optional_key in ("keep_alive", "think"):
            try:
                return self._client.chat(**attempt_kwargs)
            except Exception as error:
                message = str(error).lower()
                if optional_key in attempt_kwargs and optional_key in message:
                    attempt_kwargs.pop(optional_key, None)
                    continue
                if "think" in attempt_kwargs and "think" in message:
                    attempt_kwargs.pop("think", None)
                    continue
                if "keep_alive" in attempt_kwargs and "keep_alive" in message:
                    attempt_kwargs.pop("keep_alive", None)
                    continue
                raise
        return self._client.chat(**attempt_kwargs)

    def _call_chat(self, images: list[bytes], prompt: str) -> Any:
        """Invoke Ollama chat with structured JSON schema output."""
        messages = [
            {"role": "system", "content": PRIVACY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": prompt,
                "images": images,
            },
        ]
        chat_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "format": VlmObservation.model_json_schema(),
            "options": {"temperature": 0.2},
        }
        return self._invoke_chat(chat_kwargs)

    def warmup(self) -> tuple[bool, str]:
        """Preload the Ollama model into memory so the first real incident meets the SLA."""
        chat_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Antwoord met OK."}],
            "options": {"temperature": 0.0, "num_predict": 4},
        }
        try:
            self._invoke_chat(chat_kwargs)
            return True, f"ready (warm: {self.model})"
        except Exception as error:
            print(f"[VLM] Startup warmup failed ({self.model}): {error}")
            return False, f"offline ({self.model})"

    def _build_fallback_result(
        self,
        timestamp: datetime,
        error: Exception,
    ) -> VlmAnalysisResult:
        """Return a safe fallback Dutch report when Ollama inference is unavailable."""
        print(f"[VLM] Ollama analysis failed ({self.model}): {error}")
        fallback = VlmObservation(
            description_nl=(
                "Onverwachte verandering waargenomen in beeld terwijl de waakhond stilstond "
                "(automatische VLM-analyse tijdelijk niet beschikbaar)"
            ),
            risk_level="middel",
            is_relevant_incident=True,
            scene_category="onduidelijk",
        )
        return VlmAnalysisResult(
            observation=fallback,
            report_nl=format_dutch_report(fallback, timestamp, alarm_activated=True),
            used_fallback=True,
            error_detail=str(error),
        )

    def analyze_frame(
        self,
        frame: np.ndarray,
        timestamp: datetime,
        baseline_frame: np.ndarray | None = None,
    ) -> VlmAnalysisResult:
        """Send downscaled snapshot(s) to Gemma 4 and return a structured Dutch report."""
        try:
            current_jpeg = encode_frame_for_vlm(frame)
            if baseline_frame is not None and self.send_baseline_image:
                baseline_jpeg = encode_frame_for_vlm(baseline_frame)
                try:
                    response = self._call_chat(
                        [baseline_jpeg, current_jpeg],
                        DUAL_IMAGE_ANALYSIS_PROMPT,
                    )
                except Exception as dual_error:
                    print(
                        f"[VLM] Dual-image inference failed ({dual_error}); "
                        "falling back to single-image prompt"
                    )
                    response = self._call_chat([current_jpeg], USER_ANALYSIS_PROMPT)
            else:
                response = self._call_chat([current_jpeg], USER_ANALYSIS_PROMPT)

            raw_json = extract_message_content(response)
            observation = VlmObservation.model_validate_json(raw_json)
            return VlmAnalysisResult(
                observation=observation,
                report_nl=format_dutch_report(observation, timestamp, alarm_activated=True),
                used_fallback=False,
            )
        except Exception as error:
            return self._build_fallback_result(timestamp, error)
