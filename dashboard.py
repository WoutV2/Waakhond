"""Streamlit Incident & Live Telemetry Dashboard for De Waakhond."""
from __future__ import annotations

import sys
from pathlib import Path
import cv2
import numpy as np
import streamlit as st

WAAKHOND_ROOT = Path(__file__).resolve().parent
if str(WAAKHOND_ROOT) not in sys.path:
    sys.path.append(str(WAAKHOND_ROOT))

from src.config import load_config
from src.detector import draw_incident_boxes
from src.launcher import read_log_tail, running_pid, start_watchdog, stop_watchdog
from src.models import (
    DogState,
    IncidentRecord,
    IncidentStatus,
    OperatorAction,
    OperatorCommand,
    RiskLevel,
    RuntimeSnapshot,
)
from src.state import read_runtime_state
from src.storage import IncidentStorage, OperatorControlChannel

RISK_OPTIONS: list[RiskLevel] = ["laag", "middel", "hoog"]
STATUS_OPTIONS: list[IncidentStatus] = ["open", "acknowledged", "false_alarm", "resolved"]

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

STATUS_BADGES: dict[str, str] = {
    "open": "🟡 Open",
    "acknowledged": "✅ Bevestigd",
    "false_alarm": "🚫 Vals alarm",
    "resolved": "✔️ Afgehandeld",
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
        operator_note = " | ⏳ Wacht op instructie" if snapshot.awaiting_operator else ""
        alarm_note = " | 🚨 ALARM ACTIEF" if snapshot.alarm_active else ""
        subtitle = (
            f"Route: {snapshot.patrol_waypoint} | Houding: {snapshot.robot_pose} | "
            f"Laatste update: {updated_text}{operator_note}{alarm_note}"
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
    """Display health, false-alarm filtering, deduplication, and <10s SLA latency."""
    col1, col2, col3, col4, col5 = st.columns(5)
    cam_status = snapshot.camera_status if snapshot else "offline"
    vlm_status = snapshot.vlm_status if snapshot else "ready"
    filtered_count = snapshot.false_alarms_filtered if snapshot else 0
    dedup_count = snapshot.duplicates_suppressed if snapshot else 0

    if incidents:
        avg_latency = sum(item.latency_seconds for item in incidents) / len(incidents)
        sla_text = "✅ < 10s SLA" if avg_latency < 10.0 else "⚠️ > 10s SLA"
        latency_label = f"{avg_latency:.2f}s ({sla_text})"
    else:
        latency_label = "—"

    col1.metric("Camera", cam_status)
    col2.metric("VLM Status", vlm_status)
    col3.metric(
        "Incidenten / Vals gefilterd",
        f"{len(incidents)} / {filtered_count}",
    )
    col4.metric("Duplicaten onderdrukt", dedup_count)
    col5.metric("Gem. Analysetijd", latency_label)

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


def _dispatch_operator_action(
    storage: IncidentStorage,
    control: OperatorControlChannel,
    incident_id: str,
    action: OperatorAction,
    new_status: IncidentStatus | None,
) -> None:
    """Persist incident status change and send command to the running engine."""
    if new_status is not None:
        storage.update_incident(incident_id, status=new_status)
    control.send_command(OperatorCommand(action=action, incident_id=incident_id))


def _resolve_display_image(
    record: IncidentRecord,
    show_boxes: bool,
) -> str | np.ndarray | None:
    """Return annotated snapshot path/RGB frame when enabled, or raw snapshot path."""
    if show_boxes:
        if record.annotated_image_path:
            annotated_file = Path(record.annotated_image_path)
            if annotated_file.exists():
                return str(annotated_file)
        raw_file = Path(record.image_path)
        if raw_file.exists() and record.bounding_boxes:
            frame = cv2.imread(str(raw_file))
            if frame is not None:
                annotated = draw_incident_boxes(
                    frame,
                    record.bounding_boxes,
                    risk_level=record.risk_level,
                    label=f"{record.scene_category.upper()} [{record.risk_level.upper()}]",
                )
                return cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        return str(raw_file) if raw_file.exists() else None

    raw_file = Path(record.image_path)
    return str(raw_file) if raw_file.exists() else None


def render_latest_incident(
    incidents: list[IncidentRecord],
    storage: IncidentStorage,
    control: OperatorControlChannel,
    snapshot: RuntimeSnapshot | None,
    show_boxes: bool = True,
) -> None:
    """Show the most recent incident with Before/After comparison and operator controls."""
    st.subheader("Laatste Incident Spotlight")
    if not incidents:
        st.info(
            "Nog geen incidenten gedetecteerd. "
            "Stap tijdens WATCHING voor de camera om een incident te testen."
        )
        return

    latest = incidents[0]
    display_image = _resolve_display_image(latest, show_boxes=show_boxes)
    has_baseline = (
        latest.baseline_image_path is not None
        and Path(latest.baseline_image_path).exists()
    )
    if has_baseline:
        before_col, after_col, info_col = st.columns([1.0, 1.0, 1.3])
        before_col.image(
            str(latest.baseline_image_path),
            caption="VOOR (Referentie)",
            use_container_width=True,
        )
        if display_image is not None:
            after_col.image(
                display_image,
                caption="NA (Incident)",
                use_container_width=True,
            )
        else:
            after_col.warning(f"Snapshot niet gevonden: {latest.image_path}")
    else:
        left, info_col = st.columns([1.1, 1.4])
        if display_image is not None:
            left.image(
                display_image,
                caption=Path(latest.image_path).name,
                use_container_width=True,
            )
        else:
            left.warning(f"Snapshot niet gevonden: {latest.image_path}")

    risk_label = RISK_BADGES.get(latest.risk_level, latest.risk_level)
    status_label = STATUS_BADGES.get(latest.status, latest.status)
    alarm_badge = "🚨 Alarm geactiveerd" if latest.alarm_activated else "📝 Stil gelogd (geen buzzer)"
    local_time = latest.timestamp.astimezone().strftime("%Y-%m-%d %H:%M:%S")

    info_col.markdown(f"**Tijdstip:** {local_time} | **Status:** {status_label}")
    info_col.markdown(
        f"**Risico:** {risk_label} | **Categorie:** `{latest.scene_category}` | {alarm_badge}"
    )
    if latest.escalated_from is not None:
        info_col.warning(f"Geëscaleerd van `{latest.escalated_from}` naar `{latest.risk_level}`")
    if latest.observed_objects:
        info_col.markdown(f"**Voorwerpen:** {', '.join(latest.observed_objects)}")
    info_col.markdown(f"**Melding:** {latest.report_nl}")
    info_col.markdown(
        f"**Trigger:** `{latest.trigger_reason}` ({latest.change_ratio * 100:.1f}% beeld) | "
        f"**Latency:** `{latest.latency_seconds:.2f}s` | "
        f"**Discord:** `{latest.discord_status}` | "
        f"**Onderdrukte duplicaten:** `{latest.suppressed_duplicates}`"
    )

    btn1, btn2, btn3 = info_col.columns(3)
    if btn1.button("✅ Bevestig & Hervat", key=f"ack_{latest.incident_id}", use_container_width=True):
        _dispatch_operator_action(
            storage, control, latest.incident_id, "acknowledge", "acknowledged"
        )
        st.rerun()
    if btn2.button("🚫 Vals Alarm", key=f"false_{latest.incident_id}", use_container_width=True):
        _dispatch_operator_action(
            storage, control, latest.incident_id, "mark_false_alarm", "false_alarm"
        )
        st.rerun()
    if btn3.button(
        "🔕 Alarm Wissen",
        key=f"clear_{latest.incident_id}",
        disabled=not (snapshot and snapshot.alarm_active),
        use_container_width=True,
    ):
        _dispatch_operator_action(
            storage, control, latest.incident_id, "clear_alarm", None
        )
        st.rerun()


def render_incident_history(
    incidents: list[IncidentRecord],
    selected_risks: list[str],
    selected_statuses: list[str],
    show_boxes: bool = True,
) -> None:
    """Display the filterable chronological list of past incidents."""
    st.subheader("Incidentenlogboek")
    filtered = [
        item
        for item in incidents
        if item.risk_level in selected_risks and item.status in selected_statuses
    ]
    if not filtered:
        st.write("Geen incidenten voor de gekozen filter.")
        return

    for item in filtered:
        local_time = item.timestamp.astimezone().strftime("%H:%M:%S")
        risk_label = RISK_BADGES.get(item.risk_level, item.risk_level)
        status_label = STATUS_BADGES.get(item.status, item.status)
        alarm_tag = "🚨 Alarm" if item.alarm_activated else "📝 Stil"
        dedup_tag = (
            f" — +{item.suppressed_duplicates} dup" if item.suppressed_duplicates > 0 else ""
        )
        with st.container(border=True):
            thumb_col, body_col = st.columns([0.6, 2.4])
            display_thumb = _resolve_display_image(item, show_boxes=show_boxes)
            if display_thumb is not None:
                thumb_col.image(display_thumb, use_container_width=True)
            body_col.markdown(
                f"**{local_time}** — {risk_label} — {status_label} — {alarm_tag} — "
                f"`{item.scene_category}` — Latency `{item.latency_seconds:.2f}s` — "
                f"Discord `{item.discord_status}`{dedup_tag}"
            )
            body_col.write(item.report_nl)


def render_live_body(
    config_state_file: Path,
    storage: IncidentStorage,
    control: OperatorControlChannel,
    selected_risks: list[str],
    selected_statuses: list[str],
    show_boxes: bool = True,
) -> None:
    """Render the live telemetry banner, metrics, spotlight, and incident history."""
    snapshot = read_runtime_state(config_state_file)
    incidents = storage.load_incidents(limit=50)

    render_state_banner(snapshot)
    render_metrics(snapshot, incidents)
    st.divider()
    render_latest_incident(incidents, storage, control, snapshot, show_boxes=show_boxes)
    st.divider()
    render_incident_history(
        incidents,
        selected_risks,
        selected_statuses,
        show_boxes=show_boxes,
    )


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
    control = OperatorControlChannel(control_file=config.control_file)

    @st.fragment(run_every="2s")
    def _controls() -> None:
        render_controls(config)

    _controls()

    st.sidebar.header("Dashboard Instellingen")
    auto_refresh = st.sidebar.checkbox("Auto-refresh (elke 2s)", value=True)
    show_boxes = st.sidebar.checkbox("Toon detectieboxen op snapshots", value=True)
    selected_risks = st.sidebar.multiselect(
        "Filter op risiconiveau",
        options=RISK_OPTIONS,
        default=RISK_OPTIONS,
    )
    selected_statuses = st.sidebar.multiselect(
        "Filter op status",
        options=STATUS_OPTIONS,
        default=STATUS_OPTIONS,
    )
    if st.sidebar.button("Nu vernieuwen"):
        st.rerun()

    if auto_refresh:
        @st.fragment(run_every="2s")
        def _live_panel() -> None:
            render_live_body(
                config.state_file,
                storage,
                control,
                selected_risks,
                selected_statuses,
                show_boxes=show_boxes,
            )

        _live_panel()
    else:
        render_live_body(
            config.state_file,
            storage,
            control,
            selected_risks,
            selected_statuses,
            show_boxes=show_boxes,
        )


if __name__ == "__main__":
    main()
