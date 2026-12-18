"""Streamlit Incident & Live Telemetry Dashboard for De Waakhond."""
from __future__ import annotations

import sys
from pathlib import Path
import streamlit as st

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.config import load_config
from src.launcher import read_log_tail, running_pid, start_watchdog, stop_watchdog
from src.models import (
    DogState,
    IncidentRecord,
    RiskLevel,
    RuntimeSnapshot,
)
from src.state import read_runtime_state
from src.storage import IncidentStorage, send_operator_command

RISK_OPTIONS: list[RiskLevel] = ["laag", "middel", "hoog"]

STATE_BADGES: dict[DogState, tuple[str, str]] = {
    DogState.PATROLLING: ("PATROLLING — Aan het patrouilleren", "#2563EB"),
    DogState.SETTLING: ("SETTLING — Stabiliseren vóór detectie", "#D97706"),
    DogState.WATCHING: ("WATCHING — Stilstand (detectie actief)", "#16A34A"),
    DogState.ANALYZING: ("ANALYZING — Gemma 4 AI verifieert snapshot", "#9333EA"),
    DogState.ALERTING: ("ALERTING — Incident gedetecteerd!", "#DC2626"),
    DogState.STOPPED: ("STOPPED — Wacht op start", "#4B5563"),
}

RISK_BADGES: dict[str, str] = {
    "laag": "🟢 Laag",
    "middel": "🟠 Middel",
    "hoog": "🔴 Hoog",
}

PATROL_LABELS: dict[str, str] = {
    "straight": "Rechtdoor lopen + draaien bij muur",
    "stationary": "Stilstaan en kijken (geen patrouille)",
    "circle": "Cirkel (nog niet beschikbaar)",
}


def render_controls(config) -> None:
    """Start/stop panel: choose the patrol version and run watchdog_app.py in the background."""
    pid = running_pid(config)
    running = pid is not None

    with st.container(border=True):
        left, mid, right = st.columns([2.2, 1.4, 1.2])
        patrol = left.radio(
            "Patrouilleversie",
            options=list(PATROL_LABELS),
            format_func=PATROL_LABELS.get,
            index=0,
            key="patrol_choice",
            disabled=running,
        )
        backend_options = ["mock", "amqp", "udp"]
        backend = mid.selectbox(
            "Robot",
            options=backend_options,
            index=backend_options.index(config.robot_backend)
            if config.robot_backend in backend_options
            else 0,
            key="backend_choice",
            disabled=running,
        )
        preview = mid.checkbox("Cameravenster tonen", value=False, key="preview_choice", disabled=running)

        if running:
            right.success(f"Draait (pid {pid})")
            if right.button("⏹ Stop", type="primary", use_container_width=True):
                with st.spinner("Hond stopt..."):
                    graceful = stop_watchdog(config)
                if not graceful:
                    st.warning("Programma reageerde niet en is geforceerd gestopt.")
                st.rerun()
        else:
            right.info("Gestopt")
            if patrol == "circle":
                right.button("▶ Start", disabled=True, use_container_width=True)
            elif right.button("▶ Start", type="primary", use_container_width=True):
                with st.spinner("Starten..."):
                    started = start_watchdog(config, patrol, preview, backend)
                if not started:
                    st.error("Starten mislukt, zie de log hieronder.")
                else:
                    st.rerun()

        if right.button(
            "🐕 Blaf",
            disabled=not running,
            help="Werkt alleen als de waakhond draait.",
            use_container_width=True,
        ):
            send_operator_command(config.control_file, "bark")
            st.toast("Blaf verstuurd")

        log_text = read_log_tail(config)
        if log_text:
            with st.expander("Console-uitvoer"):
                st.code(log_text)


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
        alarm_note = " | 🚨 ALARM ACTIEF" if snapshot.alarm_active else ""
        subtitle = (
            f"Route: {snapshot.patrol_waypoint} | Houding: {snapshot.robot_pose} | "
            f"Laatste update: {updated_text}{alarm_note}"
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
    """Display health, false-alarm filtering, and <10s SLA latency."""
    col1, col2, col3, col4 = st.columns(4)
    cam_status = snapshot.camera_status if snapshot else "offline"
    vlm_status = snapshot.vlm_status if snapshot else "ready"
    filtered_count = snapshot.false_alarms_filtered if snapshot else 0

    if incidents:
        avg_latency = sum(item.latency_seconds for item in incidents) / len(incidents)
        sla_text = "✅ < 10s SLA" if avg_latency < 10.0 else "⚠️ > 10s SLA"
        latency_label = f"{avg_latency:.2f}s ({sla_text})"
    else:
        latency_label = "—"

    col1.metric("Camera", cam_status)
    col2.metric("VLM Status", vlm_status)
    col3.metric("Incidenten / Vals gefilterd", f"{len(incidents)} / {filtered_count}")
    col4.metric("Gem. Analysetijd", latency_label)

    if snapshot is not None:
        thresh = max(snapshot.motion_threshold, 0.001)
        gauge_val = min(1.0, snapshot.last_change_ratio / (thresh * 2.0))
        st.progress(
            gauge_val,
            text=(
                f"Live Beweging: {snapshot.last_change_ratio * 100:.1f}% "
                f"(drempel {thresh * 100:.1f}%) | "
                f"Bevestiging: {snapshot.consecutive_hits}/{snapshot.confirm_frames_required} frames"
            ),
        )


def render_latest_incident(incidents: list[IncidentRecord]) -> None:
    """Show the most recent incident with snapshot and VLM details."""
    st.subheader("Laatste Incident Spotlight")
    if not incidents:
        st.info(
            "Nog geen incidenten gedetecteerd. "
            "Stap tijdens WATCHING voor de camera om een incident te testen."
        )
        return

    latest = incidents[0]
    left, info_col = st.columns([1.1, 1.4])
    raw_file = Path(latest.image_path)
    if raw_file.exists():
        left.image(str(raw_file), caption=raw_file.name, use_container_width=True)
    else:
        left.warning(f"Snapshot niet gevonden: {latest.image_path}")

    risk_label = RISK_BADGES.get(latest.risk_level, latest.risk_level)
    alarm_badge = "🚨 Alarm geactiveerd" if latest.alarm_activated else "📝 Stil gelogd (geen buzzer)"
    local_time = latest.timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S")

    info_col.markdown(f"**Tijdstip:** {local_time}")
    info_col.markdown(
        f"**Risico:** {risk_label} | **Categorie:** `{latest.scene_category}` | {alarm_badge}"
    )
    if latest.observed_objects:
        info_col.markdown(f"**Voorwerpen:** {', '.join(latest.observed_objects)}")
    info_col.markdown(f"**Melding:** {latest.report_nl}")
    info_col.markdown(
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
        alarm_tag = "🚨 Alarm" if item.alarm_activated else "📝 Stil"
        with st.container(border=True):
            thumb_col, body_col = st.columns([0.6, 2.4])
            raw_file = Path(item.image_path)
            if raw_file.exists():
                thumb_col.image(str(raw_file), use_container_width=True)
            body_col.markdown(
                f"**{local_time}** — {risk_label} — {alarm_tag} — "
                f"`{item.scene_category}` — Latency `{item.latency_seconds:.2f}s` — "
                f"Discord `{item.discord_status}`"
            )
            body_col.write(item.report_nl)


def render_live_body(
    config_state_file: Path,
    storage: IncidentStorage,
    selected_risks: list[str],
) -> None:
    """Render the live telemetry banner, metrics, spotlight, and incident history."""
    snapshot = read_runtime_state(config_state_file)
    incidents = storage.load_incidents(limit=50)

    render_state_banner(snapshot)
    render_metrics(snapshot, incidents)
    st.divider()
    render_latest_incident(incidents)
    st.divider()
    render_incident_history(incidents, selected_risks)


def main() -> None:
    """Render the Streamlit Waakhond dashboard with flicker-free fragment auto-refresh."""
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

    @st.fragment(run_every="2s")
    def _controls() -> None:
        render_controls(config)

    _controls()

    st.sidebar.header("Dashboard Instellingen")
    auto_refresh = st.sidebar.checkbox("Auto-refresh (elke 2s)", value=True)
    selected_risks = st.sidebar.multiselect(
        "Filter op risiconiveau",
        options=RISK_OPTIONS,
        default=RISK_OPTIONS,
    )
    if st.sidebar.button("Nu vernieuwen"):
        st.rerun()

    if auto_refresh:
        @st.fragment(run_every="2s")
        def _live_panel() -> None:
            render_live_body(config.state_file, storage, selected_risks)

        _live_panel()
    else:
        render_live_body(config.state_file, storage, selected_risks)


if __name__ == "__main__":
    main()
