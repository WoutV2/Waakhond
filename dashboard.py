"""Streamlit Incident & Live Telemetry Dashboard for De Waakhond."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import streamlit as st

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.config import load_config
from src.models import DogState, IncidentRecord, RiskLevel, RuntimeSnapshot
from src.state import read_runtime_state
from src.storage import IncidentStorage

RISK_OPTIONS: list[RiskLevel] = ["laag", "middel", "hoog"]

STATE_BADGES: dict[DogState, tuple[str, str]] = {
    DogState.PATROLLING: ("PATROLLING — Aan het patrouilleren", "#2563EB"),
    DogState.SETTLING: ("SETTLING — Stabiliseren vóór detectie", "#D97706"),
    DogState.WATCHING: ("WATCHING — Stilstand (detectie actief)", "#16A34A"),
    DogState.ALERTING: ("ALERTING — Incident gedetecteerd!", "#DC2626"),
    DogState.STOPPED: ("STOPPED — Wacht op start", "#4B5563"),
}

RISK_BADGES: dict[str, str] = {
    "laag": "🟢 Laag",
    "middel": "🟠 Middel",
    "hoog": "🔴 Hoog",
}


def render_state_banner(snapshot: RuntimeSnapshot | None) -> None:
    """Display the prominent live DogState status banner."""
    if snapshot is None:
        label, color = ("IDLE — Start watchdog_app.py om live status te zien", "#4B5563")
        subtitle = "Nog geen state.json gevonden"
    else:
        label, color = STATE_BADGES.get(
            snapshot.dog_state,
            (snapshot.dog_state.value, "#4B5563"),
        )
        updated_text = snapshot.updated_at.astimezone().strftime("%H:%M:%S")
        subtitle = (
            f"Route: {snapshot.patrol_waypoint} | Houding: {snapshot.robot_pose} | "
            f"Laatste update: {updated_text}"
        )

    st.markdown(
        f"""
        <div style="background:{color};padding:14px 18px;border-radius:10px;color:white;margin-bottom:14px;">
            <div style="font-size:1.25rem;font-weight:700;">🐕 {label}</div>
            <div style="font-size:0.85rem;opacity:0.9;">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(
    snapshot: RuntimeSnapshot | None,
    incidents: list[IncidentRecord],
) -> None:
    """Display health, VLM call count, and average latency against the <10s SLA."""
    col1, col2, col3, col4 = st.columns(4)
    cam_status = snapshot.camera_status if snapshot else "offline"
    vlm_status = snapshot.vlm_status if snapshot else "ready"
    vlm_calls = snapshot.vlm_calls if snapshot else len(incidents)

    if incidents:
        avg_latency = sum(item.latency_seconds for item in incidents) / len(incidents)
        sla_text = "✅ < 10s SLA" if avg_latency < 10.0 else "⚠️ > 10s SLA"
        latency_label = f"{avg_latency:.2f}s ({sla_text})"
    else:
        latency_label = "—"

    col1.metric("Camera", cam_status)
    col2.metric("Robot / VLM", vlm_status)
    col3.metric("VLM Calls", vlm_calls)
    col4.metric("Gem. Analysetijd", latency_label)


def render_latest_incident(incidents: list[IncidentRecord]) -> None:
    """Show the most recent incident in a two-column spotlight."""
    st.subheader("Laatste Incident Spotlight")
    if not incidents:
        st.info(
            "Nog geen incidenten gedetecteerd. "
            "Stap tijdens WATCHING voor de camera om een incident te testen."
        )
        return

    latest = incidents[0]
    left, right = st.columns([1.1, 1.4])
    image_file = Path(latest.image_path)
    if image_file.exists():
        left.image(str(image_file), caption=image_file.name, use_container_width=True)
    else:
        left.warning(f"Snapshot niet gevonden: {latest.image_path}")

    risk_label = RISK_BADGES.get(latest.risk_level, latest.risk_level)
    local_time = latest.timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    right.markdown(f"**Tijdstip:** {local_time}")
    right.markdown(f"**Risico:** {risk_label}")
    right.markdown(f"**Melding:** {latest.report_nl}")
    right.markdown(
        f"**Trigger:** `{latest.trigger_reason}` ({latest.change_ratio * 100:.1f}% beeld) | "
        f"**Latency:** `{latest.latency_seconds:.2f}s` | "
        f"**Discord:** `{latest.discord_status}`"
    )


def render_incident_history(
    incidents: list[IncidentRecord],
    selected_risks: list[str],
) -> None:
    """Display the filterable chronological list of past incidents."""
    st.subheader("Incidentenlogboek")
    filtered = [item for item in incidents if item.risk_level in selected_risks]
    if not filtered:
        st.write("Geen incidenten voor de gekozen filter.")
        return

    for item in filtered:
        local_time = item.timestamp.astimezone().strftime("%H:%M:%S")
        risk_label = RISK_BADGES.get(item.risk_level, item.risk_level)
        with st.container(border=True):
            thumb_col, body_col = st.columns([0.6, 2.4])
            img_path = Path(item.image_path)
            if img_path.exists():
                thumb_col.image(str(img_path), use_container_width=True)
            body_col.markdown(
                f"**{local_time}** — {risk_label} — Latency `{item.latency_seconds:.2f}s` — "
                f"Discord `{item.discord_status}`"
            )
            body_col.write(item.report_nl)


def main() -> None:
    """Render the Streamlit Waakhond dashboard with optional auto-refresh."""
    st.set_page_config(
        page_title="MechDog Waakhond Dashboard",
        page_icon="🐕",
        layout="wide",
    )
    st.title("🐕 Opdracht 4 — De Waakhond Dashboard")

    config = load_config()
    storage = IncidentStorage(
        incidents_file=config.incidents_file,
        snapshots_dir=config.snapshots_dir,
    )

    st.sidebar.header("Dashboard Instellingen")
    auto_refresh = st.sidebar.checkbox("Auto-refresh (elke 2s)", value=True)
    selected_risks = st.sidebar.multiselect(
        "Filter op risiconiveau",
        options=RISK_OPTIONS,
        default=RISK_OPTIONS,
    )
    if st.sidebar.button("Nu vernieuwen"):
        st.rerun()

    snapshot = read_runtime_state(config.state_file)
    incidents = storage.load_incidents(limit=50)

    render_state_banner(snapshot)
    render_metrics(snapshot, incidents)
    st.divider()
    render_latest_incident(incidents)
    st.divider()
    render_incident_history(incidents, selected_risks)

    if auto_refresh:
        time.sleep(2.0)
        st.rerun()


if __name__ == "__main__":
    main()
