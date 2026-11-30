"""
PulseForge AI — Industrial Acoustic Anomaly Detection Platform.

A restrained, professional industrial analytics application for condition monitoring
and acoustic predictive maintenance of rotating machinery (Industrial Centrifugal Fans).

Modules:
1. Acoustic Diagnostic Studio (3-stage workflow: Select recording -> Review audio -> Run diagnostics)
2. Plant Fleet Overview (Asset condition-monitoring registry and production line context)
3. Model Benchmarks & Validation (Empirical Autoencoder vs Isolation Forest evaluation)
4. Inspection History & Audit (Searchable SQLite audit trail and CSV export)
5. System Architecture & ISO Standards (Deterministic pipeline and ISO 13374 architecture)
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `streamlit run app/dashboard.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure matplotlib uses writable cache directory in restricted environments
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
os.makedirs("/tmp/matplotlib_cache", exist_ok=True)

import altair as alt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from app.ui_components import (
    inject_custom_theme,
    render_acoustic_plots,
    render_page_header,
    render_score_threshold_bar,
    render_sidebar_brand,
    render_sidebar_equipment,
    render_sidebar_footer,
    render_stage_header,
)

# Backwards-compatible alias for testing
plot_acoustic_features = render_acoustic_plots
from src.config import AppConfig, MACHINE_FAMILY_METADATA, resolve_supabase_credentials
from src.copilot import IndustrialCopilot
from src.decision import DecisionStatus
from src.persistence import AnalysisStore
from src.schemas import AnalysisResult
from src.service import PulseForgeService

logger = logging.getLogger("pulseforge.dashboard")


# ---------------------------------------------------------------------------
# Streamlit Page Setup & Design Tokens
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PulseForge AI | Acoustic Diagnostics",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject cohesive light-precision theme CSS & animations
inject_custom_theme()


@st.cache_data(max_entries=16, show_spinner=False)
def _render_acoustic_png_cached(
    audio_id: str,
    audio_bytes: bytes,
    n_fft: int,
    hop_length: int,
    n_mels: int,
    fmin: float,
    fmax: float | None,
) -> bytes:
    """Decode and cache waveform + log-Mel spectrogram PNG bytes by audio hash for instant reruns."""
    sig_data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    if sig_data.ndim > 1:
        sig_data = np.mean(sig_data, axis=1)
    fig = render_acoustic_plots(
        sig_data,
        sr,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=fmax,
    )
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.fragment
def _render_copilot_fragment(
    cached_id: str,
    result: AnalysisResult,
    effective_groq_key: str | None,
    short_machine_label: str,
    active_meta: dict[str, str],
) -> None:
    """Isolated fragment for AI Maintenance Copilot work orders and interactive technician Q&A."""
    c_tab1, c_tab2 = st.tabs(
        [":material/assignment: Maintenance Work Order", ":material/chat: Technician Copilot Chat"]
    )

    with c_tab1:
        col_gen, col_stat = st.columns([2, 3], vertical_alignment="center")
        with col_gen:
            generate_clicked = st.button(
                "Generate / Refresh Work Order",
                icon=":material/bolt:",
                key="btn_generate_work_order",
                type="primary",
                width="stretch",
            )
        with col_stat:
            if effective_groq_key:
                st.caption(":green-badge[Groq LPU Connected] Live reasoning via `llama-3.1-8b-instant`.")
            else:
                st.caption(":gray-badge[Deterministic SOP Engine] Offline industrial rule-based fallback active.")

        wo_cache_key = f"wo_{cached_id}"
        if generate_clicked or wo_cache_key not in st.session_state:
            with st.spinner("Compiling telemetry and generating maintenance work order..."):
                wo = copilot.generate_work_order(
                    result=result,
                    machine_id=f"{result.machine_type}_{result.machine_id}",
                    override_key=effective_groq_key,
                )
                st.session_state[wo_cache_key] = wo

        wo = st.session_state.get(wo_cache_key)
        if wo:
            urgency = wo.get("urgency", "ROUTINE")
            urgency_color = "#991B1B" if urgency in ("PRIORITY_INSPECTION", "IMMEDIATE_ACTION") else "#166534"
            urgency_bg = "#FEF2F2" if urgency in ("PRIORITY_INSPECTION", "IMMEDIATE_ACTION") else "#F0FDF4"
            urgency_border = "#FECACA" if urgency in ("PRIORITY_INSPECTION", "IMMEDIATE_ACTION") else "#BBF7D0"

            safety_items = "".join(f"<li>{item}</li>" for item in wo.get("safety_checklist", []))
            step_items = "".join(f"<li>{step}</li>" for step in wo.get("recommended_steps", []))
            tools_str = ", ".join(wo.get("required_tools", [])) or "Standard maintenance toolkit"
            ppe_str = ", ".join(wo.get("required_ppe", [])) or "Standard facility PPE"

            st.markdown(
                f"""
                <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 1.2rem; margin-top: 0.6rem; box-shadow: 0 2px 6px rgba(15,23,42,0.04);">
                    <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #E2E8F0; padding-bottom: 0.6rem; margin-bottom: 0.8rem;">
                        <div>
                            <span style="font-family: monospace; font-size: 0.88rem; font-weight: 700; color: #0D9488;">{wo.get('work_order_id', 'WO-FAN-2026-0001')}</span>
                            <span style="font-size: 0.8rem; color: #64748B; margin-left: 0.8rem;">Asset: <strong>{wo.get('asset_id', 'fan_id_00')}</strong></span>
                        </div>
                        <span style="font-size: 0.72rem; font-weight: 700; color: {urgency_color}; background: {urgency_bg}; border: 1px solid {urgency_border}; padding: 3px 10px; border-radius: 4px; text-transform: uppercase;">
                            {urgency}
                        </span>
                    </div>
                    <div style="margin-bottom: 0.8rem;">
                        <div style="font-size: 0.75rem; font-weight: 700; text-transform: uppercase; color: #64748B; letter-spacing: 0.05em;">Suspected Mechanism & Condition</div>
                        <div style="font-size: 0.95rem; font-weight: 600; color: #172033; margin-top: 0.2rem;">{wo.get('suspected_mechanism', 'N/A')}</div>
                        <div style="font-size: 0.8rem; color: #0D9488; margin-top: 0.2rem;">ISO 10816 Severity Classification: <strong>{wo.get('iso_severity_zone', 'N/A')}</strong></div>
                    </div>
                    <div style="background: #FFFBEB; border-left: 3px solid #F59E0B; padding: 0.6rem 0.8rem; border-radius: 0 4px 4px 0; margin-bottom: 0.8rem;">
                        <div style="font-size: 0.76rem; font-weight: 700; color: #92400E; text-transform: uppercase; margin-bottom: 0.2rem;">Mandatory OSHA Lockout/Tagout (LOTO) Checklist:</div>
                        <ul style="margin: 0; padding-left: 1.2rem; font-size: 0.82rem; color: #78350F; line-height: 1.45;">
                            {safety_items}
                        </ul>
                    </div>
                    <div style="margin-bottom: 0.8rem;">
                        <div style="font-size: 0.76rem; font-weight: 700; color: #172033; text-transform: uppercase; margin-bottom: 0.3rem;">Actionable Inspection Steps:</div>
                        <ol style="margin: 0; padding-left: 1.2rem; font-size: 0.85rem; color: #334155; line-height: 1.55;">
                            {step_items}
                        </ol>
                    </div>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.8rem; margin-bottom: 0.8rem; font-size: 0.8rem;">
                        <div style="background: #F8FAFC; padding: 0.6rem; border-radius: 6px; border: 1px solid #E2E8F0;">
                            <strong style="color: #475569;">Required Mechanical Tools:</strong>
                            <div style="color: #334155; margin-top: 0.2rem;">{tools_str}</div>
                        </div>
                        <div style="background: #F8FAFC; padding: 0.6rem; border-radius: 6px; border: 1px solid #E2E8F0;">
                            <strong style="color: #475569;">Mandatory PPE:</strong>
                            <div style="color: #334155; margin-top: 0.2rem;">{ppe_str}</div>
                        </div>
                    </div>
                    <div style="border-top: 1px solid #E2E8F0; padding-top: 0.6rem; font-size: 0.78rem; color: #64748B; display: flex; justify-content: space-between;">
                        <span>Engine: <strong>{wo.get('ai_engine', 'Copilot Engine')}</strong></span>
                        <span>Created: {wo.get('created_at', 'Now')}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.download_button(
                label="Export Work Order (JSON)",
                icon=":material/download:",
                data=json.dumps(wo, indent=2),
                file_name=f"{wo.get('work_order_id', 'work_order')}.json",
                mime="application/json",
                key="dl_work_order_json",
            )

    with c_tab2:
        st.caption(
            f"Ask questions regarding acoustic fault signatures, ISO 10816 severity thresholds, or {short_machine_label} maintenance SOPs."
        )

        col_p1, col_p2, col_p3 = st.columns(3)
        prompt_to_send = None
        with col_p1:
            if st.button("Why this status?", icon=":material/search:", key="chip_why_status", width="stretch"):
                prompt_to_send = f"Explain in technical terms why status '{result.status.value}' was assigned to this {short_machine_label} recording."
        with col_p2:
            if st.button("Inspection protocol", icon=":material/build:", key="chip_bearing", width="stretch"):
                prompt_to_send = f"What specific physical inspection steps and tools are required to verify the {short_machine_label} condition ({active_meta.get('inspection_focus', 'component integrity')})?"
        with col_p3:
            if st.button("ISO 10816 correlation", icon=":material/monitoring:", key="chip_iso", width="stretch"):
                prompt_to_send = "How does this acoustic anomaly reconstruction error correlate with ISO 10816 vibration severity zones?"

        chat_history_key = f"chat_history_{cached_id}"
        if chat_history_key not in st.session_state:
            st.session_state[chat_history_key] = [
                {
                    "role": "assistant",
                    "content": (
                        f"Hello, I am the PulseForge AI Maintenance Copilot. I have reviewed the acoustic telemetry for "
                        f"`{result.machine_type}_{result.machine_id}` (Status: **{result.status.value.upper()}**). "
                        "How can I assist your physical inspection or maintenance planning?"
                    ),
                }
            ]

        for message in st.session_state[chat_history_key]:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        user_input = st.chat_input("Ask the maintenance copilot a question...", key=f"copilot_chat_input_{cached_id}")
        active_prompt = prompt_to_send or user_input

        if active_prompt:
            st.session_state[chat_history_key].append({"role": "user", "content": active_prompt})
            with st.chat_message("user"):
                st.markdown(active_prompt)

            with st.chat_message("assistant"):
                with st.spinner("Copilot analyzing telemetry and industrial SOP..."):
                    assistant_reply = copilot.chat_response(
                        messages=st.session_state[chat_history_key],
                        result=result,
                        machine_id=f"{result.machine_type}_{result.machine_id}",
                        override_key=effective_groq_key,
                    )
                    st.markdown(assistant_reply)
                    st.session_state[chat_history_key].append(
                        {"role": "assistant", "content": assistant_reply}
                    )


@st.fragment
def _render_audit_trail_fragment(df_runs: pd.DataFrame) -> None:
    """Isolated fragment for filtering and exporting audit records without full-page reruns."""
    max_score_val = max(float(df_runs["Anomaly Score"].max()), 1.5)
    c_filter, c_export = st.columns([3, 1], vertical_alignment="bottom")
    with c_filter:
        status_options = ["ALL", "NORMAL", "POSSIBLE_ANOMALY", "NEEDS_REVIEW"]
        filter_status = st.segmented_control(
            "Filter by decision status",
            options=status_options,
            default="ALL",
            key="audit_status_filter",
        )

    active_filter = filter_status or "ALL"
    filtered_df = df_runs if active_filter == "ALL" else df_runs[df_runs["Decision Status"] == active_filter]

    with c_export:
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export CSV for Plant ERP",
            icon=":material/download:",
            data=csv_data,
            file_name=f"pulseforge_audit_export_{active_filter.lower()}.csv",
            mime="text/csv",
            width="stretch",
        )

    st.dataframe(
        filtered_df,
        width="stretch",
        hide_index=True,
        alt="Acoustic inspection audit log with decision status, anomaly score bar, threshold, and sync state",
        column_config={
            "Anomaly Score": st.column_config.ProgressColumn(
                "Anomaly Score",
                min_value=0.0,
                max_value=round(max_score_val, 4),
                format="%.4f",
            ),
            "Threshold": st.column_config.NumberColumn("Threshold", format="%.4f"),
            "Latency (ms)": st.column_config.NumberColumn("Latency (ms)", format="%d ms"),
        },
    )
    st.caption(f"Showing {len(filtered_df)} of {len(df_runs)} total audit records.")


# ---------------------------------------------------------------------------
# Service Initialization & Caching
# ---------------------------------------------------------------------------
@st.cache_resource
def get_service() -> PulseForgeService:
    """Initialize and cache the PulseForgeService pipeline singleton."""
    cfg = AppConfig()
    db_path = cfg.paths.project_root / "data" / "analysis_history.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    secrets_obj = None
    try:
        secrets_obj = st.secrets
    except Exception:
        secrets_obj = None
    sb_url, sb_key = resolve_supabase_credentials(secrets_provider=secrets_obj)
    running_under_pytest = bool(os.environ.get("PYTEST_CURRENT_TEST"))
    enable_cloud = bool(cfg.supabase.enabled and sb_url and sb_key and not running_under_pytest)
    store = AnalysisStore(
        db_path,
        supabase_url=sb_url,
        supabase_key=sb_key,
        enable_cloud=enable_cloud,
        timeout_seconds=cfg.supabase.timeout_seconds,
        probe_ttl_seconds=cfg.supabase.probe_ttl_seconds,
    )
    return PulseForgeService(config=cfg, store=store)


service = get_service()
config = service.config

# Hybrid Cloud / Offline Failover Status & Automatic Reconnect Sync
persistence_status = service.sync_cloud_store(force=False)
_prev_persist_mode = st.session_state.get("_prev_persistence_mode")
_cur_persist_mode = persistence_status.get("mode", "local_only")
_synced_now = int(persistence_status.get("last_synced_count") or 0)

if _cur_persist_mode == "offline_sqlite":
    if _prev_persist_mode != "offline_sqlite" and not st.session_state.get("_offline_popup_shown", False):
        st.toast("Offline Mode : Operating Locally", icon="⚠️")
        st.session_state["_offline_popup_shown"] = True
elif _cur_persist_mode == "supabase":
    st.session_state["_offline_popup_shown"] = False
    if _synced_now > 0:
        st.toast(
            f"Back Online — Synced {_synced_now} local record(s) to Cloud",
            icon="✅",
        )
    elif _prev_persist_mode == "offline_sqlite":
        st.toast("Connection Restored — Cloud Database Active", icon="✅")

st.session_state["_prev_persistence_mode"] = _cur_persist_mode


@st.cache_resource
def get_copilot() -> IndustrialCopilot:
    """Initialize and cache the Industrial AI Copilot singleton."""
    return IndustrialCopilot()


copilot = get_copilot()


# ---------------------------------------------------------------------------
# Sidebar: Navigation & Equipment Telemetry
# ---------------------------------------------------------------------------
with st.sidebar:
    # 1. Clean brand block (no scattered emoji)
    render_sidebar_brand()
    st.divider()

    # 2. Application-style navigation menu
    selected_view = st.radio(
        "Navigation",
        options=[
            "Acoustic Diagnostic Studio",
            "Plant Fleet Overview",
            "Model Benchmarks & Validation",
            "Inspection History & Audit",
            "System Architecture & ISO",
        ],
        index=0,
        key="main_navigation_radio",
    )
    st.divider()

    # 2b. Multi-Machine Fleet Family Selector (Milestone M12, synced with Studio selector)
    machine_options = list(config.supported_machine_types)
    if (
        "active_machine_type" not in st.session_state
        or st.session_state["active_machine_type"] not in machine_options
    ):
        st.session_state["active_machine_type"] = (
            config.default_machine_type
            if config.default_machine_type in machine_options
            else machine_options[0]
        )

    def _on_sidebar_machine_change() -> None:
        chosen = st.session_state.get("selected_machine_type_box")
        if chosen in machine_options:
            st.session_state["active_machine_type"] = chosen

    def _on_studio_machine_change() -> None:
        chosen = st.session_state.get("studio_machine_selector")
        if chosen in machine_options:
            st.session_state["active_machine_type"] = chosen

    st.session_state["selected_machine_type_box"] = st.session_state["active_machine_type"]
    selected_machine_type = st.selectbox(
        "Equipment Family",
        options=machine_options,
        format_func=lambda mt: MACHINE_FAMILY_METADATA.get(mt, {}).get("short_name", mt.title()),
        key="selected_machine_type_box",
        on_change=_on_sidebar_machine_change,
    )
    active_meta = MACHINE_FAMILY_METADATA.get(selected_machine_type, {})
    active_bundle = service.registry.get_bundle(selected_machine_type)

    # 3. Monitored equipment context (compact label/value pairs, monospace ID)
    render_sidebar_equipment(
        asset=active_meta.get("display_name", f"Industrial {selected_machine_type.title()}"),
        equipment_id=active_meta.get("default_asset_label", f"{selected_machine_type}_id_00"),
        facility="Plant Alpha — Multi-Line",
        sensor="16 kHz / 16-bit PCM",
    )
    st.divider()

    # 4. ML Engine Specifications (Real thresholds from validation calibration)
    ae_thresh = (
        active_bundle.detector.threshold
        if active_bundle and active_bundle.detector and active_bundle.detector.threshold is not None
        else 0.8904
    )
    fam_thresh = (
        active_bundle.familiarity.threshold
        if active_bundle and active_bundle.familiarity and active_bundle.familiarity.threshold is not None
        else 9.2549
    )

    st.markdown(
        """
        <div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 0.35rem;">
            ML Engine Reference
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="sidebar-context-box">
            <div class="context-row">
                <span class="context-label">Primary Detector</span>
                <span class="context-val">Deep Autoencoder</span>
            </div>
            <div class="context-row">
                <span class="context-label">Bottleneck Dims</span>
                <span class="context-val">16 Latent</span>
            </div>
            <div class="context-row">
                <span class="context-label">Anomaly Threshold</span>
                <span class="context-val" style="color: #5EEAD4;">{ae_thresh:.4f}</span>
            </div>
            <div class="context-row">
                <span class="context-label">Familiarity Limit</span>
                <span class="context-val" style="color: #FCD34D;">{fam_thresh:.4f}</span>
            </div>
            <div class="context-row">
                <span class="context-label">Baseline Model</span>
                <span class="context-val">Isolation Forest</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Quick Audit Summary & Cloud Sync Status
    _p_mode = persistence_status.get("mode", "local_only")
    _p_pending = int(persistence_status.get("pending_sync_count") or 0)
    if _p_mode == "supabase":
        _sync_html = '<span style="color:#34D399; font-weight:600;"><span class="pf-live-dot"></span>Cloud Connection: Online</span>'
    elif _p_mode == "offline_sqlite":
        _pending_suffix = f" ({_p_pending} queued)" if _p_pending > 0 else ""
        _sync_html = f'<span style="color:#FBBF24; font-weight:600;">⚠ Offline Mode : Operating Locally{_pending_suffix}</span>'
    else:
        _sync_html = '<span style="color:#94A3B8;">○ Local SQLite Database</span>'

    st.markdown(
        f"""
        <div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.8rem; margin-bottom: 0.25rem;">
            Database Sync
        </div>
        <div style="font-size: 0.75rem; margin-bottom: 0.45rem;">{_sync_html}</div>
        """,
        unsafe_allow_html=True,
    )
    if persistence_status.get("cloud_configured") and (_p_mode == "offline_sqlite" or _p_pending > 0):
        if st.button("Retry Cloud Sync", width="stretch", key="retry_supabase_sync_btn"):
            service.sync_cloud_store(force=True)
            st.rerun()

    st.markdown(
        """
        <div style="font-size: 0.72rem; font-weight: 700; color: #94A3B8; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 0.6rem; margin-bottom: 0.35rem;">
            Recent Inspections
        </div>
        """,
        unsafe_allow_html=True,
    )
    recent_runs = service.get_history(limit=3)
    if recent_runs:
        for r in recent_runs:
            s_val = r.get("decision_status", "unknown")
            icon = "●"
            icon_color = "#34D399" if s_val == "normal" else "#F87171" if s_val == "possible_anomaly" else "#FBBF24"
            label = r.get("input_label") or "audio.wav"
            score = r.get("anomaly_score", 0.0)
            ms = r.get("processing_ms", 0)
            st.markdown(
                f"""
                <div style="font-size: 0.76rem; padding: 0.2rem 0; border-bottom: 1px solid #1E314B;">
                    <span style="color: {icon_color}; font-size: 0.85rem; margin-right: 0.3rem;">{icon}</span>
                    <strong style="color: #F1F5F9;">{label[:18]}</strong>
                    <div style="color: #94A3B8; font-size: 0.7rem; margin-left: 1rem;">
                        Score: {score:.3f} | {ms}ms
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if st.button("Clear Audit Log", width="stretch", key="clear_sidebar_history_btn"):
            service.clear_history()
            st.rerun()
    else:
        st.caption("No inspection records in database.")
    st.divider()

    # 6. Factory Brain: Groq AI Copilot Settings
    with st.expander("AI Copilot Settings (Groq)", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.74rem; color: #94A3B8; margin-bottom: 0.4rem; line-height: 1.4;">
                Connect free Groq API key for live <code>llama-3.1-8b-instant</code> maintenance reasoning.
            </div>
            """,
            unsafe_allow_html=True,
        )
        groq_input = st.text_input(
            "Groq API Key",
            type="password",
            value=st.session_state.get("user_groq_api_key", ""),
            placeholder="gsk_...",
            help="Free key from console.groq.com. Can also be set in .env or Streamlit Secrets.",
            key="sidebar_groq_key_input",
        )
        if groq_input:
            st.session_state["user_groq_api_key"] = groq_input

        eff_key = copilot.get_api_key(override_key=st.session_state.get("user_groq_api_key"))
        if eff_key:
            st.markdown(
                """
                <div style="font-size: 0.75rem; color: #34D399; font-weight: 600; margin-top: 0.3rem;">
                    ● Groq LPU Active (llama-3.1-8b)
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div style="font-size: 0.75rem; color: #94A3B8; margin-top: 0.3rem;">
                    ○ Offline SOP Mode (Deterministic)
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 7. Honest footer
    render_sidebar_footer()


# Workspace-level Offline Mode notification banner (visible across all views)
if persistence_status.get("mode") == "offline_sqlite":
    _pending_cnt = int(persistence_status.get("pending_sync_count") or 0)
    _queue_msg = (
        f" **{_pending_cnt} local inspection record(s)** queued in SQLite and will upload to Cloud automatically once internet returns."
        if _pending_cnt > 0
        else " Inspection records are safely saved to local SQLite and will sync to Cloud automatically once internet returns."
    )
    st.warning(
        f"**Offline Mode : Operating Locally** — Cloud database is currently unreachable.{_queue_msg}",
        icon="⚠️",
    )


# ===========================================================================
# VIEW 1: ACOUSTIC DIAGNOSTIC STUDIO
# ===========================================================================
if selected_view == "Acoustic Diagnostic Studio":
    render_page_header(
        title="Acoustic Diagnostic Studio",
        subtitle=f"Analyze {active_meta.get('short_name', selected_machine_type).lower()} recordings and inspect acoustic fault signatures.",
        badge_label=f"Target: {selected_machine_type}_id_00",
    )

    # Prominent Equipment Family Switcher (mirrored and synchronized with Sidebar)
    st.session_state["studio_machine_selector"] = st.session_state["active_machine_type"]
    with st.container(border=True):
        eq_col_left, eq_col_right = st.columns([3, 2], vertical_alignment="center")
        with eq_col_left:
            st.markdown("**Equipment Family**")
            st.segmented_control(
                "Equipment Family",
                options=machine_options,
                format_func=lambda mt: MACHINE_FAMILY_METADATA.get(mt, {}).get("short_name", mt.title()),
                key="studio_machine_selector",
                on_change=_on_studio_machine_change,
                label_visibility="collapsed",
                width="stretch",
            )
        with eq_col_right:
            st.caption(
                f"**Active Model:** `{active_meta.get('display_name', selected_machine_type.title())}`  \n"
                f"**Inspection Focus:** {active_meta.get('inspection_focus', 'acoustic anomaly detection')}  \n"
                f"**Calibrated AE Threshold:** `{ae_thresh:.4f}` | **Familiarity Limit:** `{fam_thresh:.4f}`"
            )

    demo_dir = config.paths.project_root / "demo_audio"

    # Initialize session state keys for reliable state management
    if "active_audio_bytes" not in st.session_state:
        st.session_state["active_audio_bytes"] = None
    if "active_audio_filename" not in st.session_state:
        st.session_state["active_audio_filename"] = ""
    if "active_audio_source" not in st.session_state:
        st.session_state["active_audio_source"] = ""
    if "active_audio_id" not in st.session_state:
        st.session_state["active_audio_id"] = None
    if "analysis_cache" not in st.session_state:
        st.session_state["analysis_cache"] = None

    # -----------------------------------------------------------------------
    # STAGE 1: SELECT RECORDING
    # -----------------------------------------------------------------------
    render_stage_header(1, "Select Recording")

    input_mode = st.radio(
        "Input Mode",
        options=["Upload recording", "Try demo scenarios"],
        horizontal=True,
        label_visibility="collapsed",
        key="input_mode_radio",
    )

    selected_bytes: bytes | None = None
    selected_filename: str = ""
    selected_source_kind: str = ""

    if input_mode == "Upload recording":
        with st.container(border=True):
            st.markdown("**Upload a machine recording**")
            st.caption(
                "Select an industrial WAV recording. Supported: 16-bit uncompressed WAV (16 kHz recommended; "
                "multi-channel audio is automatically downmixed to single-channel). Duration: 0.5s–30.0s. Max file size: 10 MB."
            )
            uploaded_file = st.file_uploader(
                "Upload machine audio recording (.wav format)",
                type=["wav"],
                key="studio_file_uploader",
                label_visibility="collapsed",
            )
            if uploaded_file is not None:
                selected_bytes = uploaded_file.read()
                selected_filename = uploaded_file.name
                selected_source_kind = "uploaded"
            else:
                st.caption("No custom file selected yet. Select a WAV file above or switch to 'Try demo scenarios'.")

    else:
        with st.container(border=True):
            st.markdown("**Select a curated demonstration scenario**")
            st.caption(
                "Test pre-calibrated baseline and fault recordings from the MIMII industrial dataset:"
            )

            DEMO_CATALOG_BY_MACHINE = {
                "fan": {
                    "Scenario 1: Normal baseline fan (nominal continuous load)": "01_normal_fan.wav",
                    "Scenario 2: Bearing rattle anomaly (harmonic degradation fault)": "02_bearing_anomaly.wav",
                    "Scenario 3: Silent sensor failure (disconnected microphone, RMS < 0.001)": "03_silent_sensor_failure.wav",
                    "Scenario 4: Clipped sensor saturation (severe ADC gain overflow)": "04_clipped_sensor_saturation.wav",
                    "Scenario 5: Unfamiliar acoustic noise (out-of-distribution background shift)": "05_unfamiliar_operating_noise.wav",
                },
                "pump": {
                    "Scenario 1: Centrifugal Pump normal (healthy steady flow)": "06_pump_normal.wav",
                    "Scenario 2: Pump anomaly (impeller cavitation / mechanical seal defect)": "07_pump_anomaly.wav",
                    "Scenario 3: Silent sensor failure (disconnected microphone, RMS < 0.001)": "03_silent_sensor_failure.wav",
                    "Scenario 4: Clipped sensor saturation (severe ADC gain overflow)": "04_clipped_sensor_saturation.wav",
                    "Scenario 5: Unfamiliar acoustic noise (out-of-distribution background shift)": "05_unfamiliar_operating_noise.wav",
                },
                "valve": {
                    "Scenario 1: Control Valve normal (crisp nominal actuation)": "08_valve_normal.wav",
                    "Scenario 2: Valve anomaly (internal seat leakage / solenoid chatter)": "09_valve_anomaly.wav",
                    "Scenario 3: Silent sensor failure (disconnected microphone, RMS < 0.001)": "03_silent_sensor_failure.wav",
                    "Scenario 4: Clipped sensor saturation (severe ADC gain overflow)": "04_clipped_sensor_saturation.wav",
                    "Scenario 5: Unfamiliar acoustic noise (out-of-distribution background shift)": "05_unfamiliar_operating_noise.wav",
                },
                "slider": {
                    "Scenario 1: Linear Slide Rail normal (smooth lubricated stroke)": "10_slider_normal.wav",
                    "Scenario 2: Slide Rail anomaly (ball-screw pitting / lubrication defect)": "11_slider_anomaly.wav",
                    "Scenario 3: Silent sensor failure (disconnected microphone, RMS < 0.001)": "03_silent_sensor_failure.wav",
                    "Scenario 4: Clipped sensor saturation (severe ADC gain overflow)": "04_clipped_sensor_saturation.wav",
                    "Scenario 5: Unfamiliar acoustic noise (out-of-distribution background shift)": "05_unfamiliar_operating_noise.wav",
                },
            }
            DEMO_CHOICES = DEMO_CATALOG_BY_MACHINE.get(selected_machine_type, DEMO_CATALOG_BY_MACHINE["fan"])

            demo_selection = st.radio(
                "Choose Demo Scenario:",
                options=list(DEMO_CHOICES.keys()),
                index=0,
                key=f"demo_scenario_radio_{selected_machine_type}",
            )
            selected_filename = DEMO_CHOICES[demo_selection]
            demo_file_path = demo_dir / selected_filename
            if demo_file_path.is_file():
                selected_bytes = demo_file_path.read_bytes()
                selected_source_kind = "demo_sample"
            else:
                st.error(f"Demo file not found on disk: {demo_file_path}")

    # Synchronize state when input or machine family changes
    if selected_bytes is not None:
        input_hash = f"{selected_machine_type}:{hashlib.sha256(selected_bytes).hexdigest()[:16]}"
        if st.session_state["active_audio_id"] != input_hash:
            st.session_state["active_audio_bytes"] = selected_bytes
            st.session_state["active_audio_filename"] = selected_filename
            st.session_state["active_audio_source"] = selected_source_kind
            st.session_state["active_audio_id"] = input_hash
            # Invalidate results from previous recording so old predictions never show under new input
            st.session_state["analysis_cache"] = None

    # -----------------------------------------------------------------------
    # STAGE 2: REVIEW AUDIO
    # -----------------------------------------------------------------------
    render_stage_header(2, "Review Audio")

    has_active_audio = (
        st.session_state["active_audio_bytes"] is not None
        and len(st.session_state["active_audio_bytes"]) > 0
    )

    if not has_active_audio:
        st.info("Select or upload an audio recording in Stage 1 to preview its waveform and run analysis.")
    else:
        active_bytes = st.session_state["active_audio_bytes"]
        active_name = st.session_state["active_audio_filename"]
        active_source = st.session_state["active_audio_source"]

        # Parse technical audio properties safely
        meta_sr = config.audio.sample_rate
        meta_duration = 0.0
        meta_channels = 1
        decode_error: str | None = None

        try:
            stream = io.BytesIO(active_bytes)
            with sf.SoundFile(stream) as sf_desc:
                meta_sr = sf_desc.samplerate
                meta_channels = sf_desc.channels
                meta_duration = len(sf_desc) / float(meta_sr)
        except Exception as e:
            decode_error = f"Audio decoding failed: {e}"

        with st.container(border=True):
            if decode_error:
                st.error(f"⚠️ {decode_error}. Please provide an uncorrupted 16-bit WAV file.")
            else:
                col_player, col_info = st.columns([2, 1])
                with col_player:
                    st.audio(active_bytes, format="audio/wav")
                with col_info:
                    source_label = "Uploaded File" if active_source == "uploaded" else "Curated Demo"
                    channel_str = "Mono" if meta_channels == 1 else f"{meta_channels} Channels (Downmixed)"
                    st.markdown(
                        f"""
                        <div class="review-meta-item"><strong>Source:</strong> {source_label} ({active_name})</div>
                        <div class="review-meta-item"><strong>Duration:</strong> {meta_duration:.2f} s</div>
                        <div class="review-meta-item"><strong>Format:</strong> {meta_sr:,} Hz | {channel_str}</div>
                        <div class="review-meta-item"><strong>Size:</strong> {len(active_bytes) / 1024:.1f} KB</div>
                        """,
                        unsafe_allow_html=True,
                    )

        # -------------------------------------------------------------------
        # STAGE 3: RUN DIAGNOSTICS
        # -------------------------------------------------------------------
        render_stage_header(3, "Run Diagnostics")

        col_run, col_hint = st.columns([1, 2], vertical_alignment="center")
        with col_run:
            run_clicked = st.button(
                "Run acoustic analysis",
                type="primary",
                disabled=(decode_error is not None),
                width="stretch",
                key="run_acoustic_analysis_btn",
            )
        with col_hint:
            if st.session_state["analysis_cache"] is None:
                st.caption("Click to execute feature extraction, Autoencoder reconstruction, and latent familiarity checks.")
            else:
                st.caption("Analysis complete. Results are displayed below.")

        if run_clicked:
            with st.spinner("Processing audio through feature extraction, Autoencoder, and decision policy..."):
                try:
                    res, sig, rid = service.analyze_bytes(
                        active_bytes,
                        filename=active_name,
                        machine_id="id_00",
                        machine_type=selected_machine_type,
                        source_kind=active_source or "uploaded",
                        record_to_db=True,
                    )
                    st.session_state["analysis_cache"] = {
                        "id": st.session_state["active_audio_id"],
                        "result": res,
                        "audio_sig": sig,
                        "run_id": rid,
                    }
                    _post_status = service.get_persistence_status()
                    if _post_status.get("mode") == "offline_sqlite":
                        st.toast("Offline Mode : Operating Locally", icon="⚠️")
                    elif int(_post_status.get("last_synced_count") or 0) > 0:
                        st.toast(
                            f"Synced {int(_post_status['last_synced_count'])} record(s) to Cloud",
                            icon="✅",
                        )
                except Exception as ex:
                    st.error(f"Analysis Error: {ex}")
                    st.session_state["analysis_cache"] = None

    # -----------------------------------------------------------------------
    # RESULTS AREA (DISPLAYED ONLY WHEN VALID ANALYSIS EXISTS)
    # -----------------------------------------------------------------------
    cached = st.session_state["analysis_cache"]
    if cached is not None and cached["id"] == st.session_state.get("active_audio_id"):
        result: AnalysisResult = cached["result"]
        run_id = cached["run_id"]

        st.divider()
        st.markdown("### Diagnostic Assessment & Evidence")

        # 1. Primary Decision Card (Accessible High-Contrast)
        status = result.status
        if status == DecisionStatus.NORMAL:
            card_class = "card-normal"
            badge_class = "badge-normal"
            headline_class = "headline-normal"
            badge_text = "NORMAL"
            headline_text = "Normal Acoustic Operation Confirmed"
        elif status == DecisionStatus.POSSIBLE_ANOMALY:
            card_class = "card-anomaly"
            badge_class = "badge-anomaly"
            headline_class = "headline-anomaly"
            badge_text = "POSSIBLE ANOMALY"
            headline_text = "Acoustic Anomaly Detected"
        elif status == DecisionStatus.NEEDS_REVIEW:
            card_class = "card-review"
            badge_class = "badge-review"
            headline_class = "headline-review"
            badge_text = "NEEDS REVIEW"
            headline_text = "Signal Quality or Domain Shift Review Required"
        else:
            card_class = "card-invalid"
            badge_class = "badge-invalid"
            headline_class = "headline-invalid"
            badge_text = "INVALID INPUT"
            headline_text = "Invalid Audio Input"

        st.markdown(
            f"""
            <div class="decision-card {card_class}">
                <span class="status-badge {badge_class}">{badge_text}</span>
                <div class="decision-headline {headline_class}">{headline_text}</div>
                <p style="font-size: 0.95rem; color: #172033; margin: 0.4rem 0 0.6rem 0; line-height: 1.5;">
                    {result.explanation}
                </p>
                <div class="action-box">
                    <strong>Recommended Operator Action:</strong> {result.recommended_action}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. Diagnostic Telemetry Metrics
        score_val = (
            result.model_prediction.anomaly_score
            if result.model_prediction
            else 0.0
        )
        score_thresh = (
            result.model_prediction.threshold
            if result.model_prediction
            else ae_thresh
        )
        fam_dist = (
            result.familiarity.score
            if result.familiarity and result.familiarity.score is not None
            else 0.0
        )
        is_fam = result.familiarity.is_familiar if result.familiarity else True
        peak_seg = (
            max(result.model_prediction.segment_scores)
            if result.model_prediction and result.model_prediction.segment_scores
            else score_val
        )
        is_quality_passed = result.quality.passed

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            score_color = "#991B1B" if score_val >= score_thresh else "#166534"
            st.markdown(
                f"""
                <div class="metric-tile">
                    <div class="metric-tile-label">Reconstruction Error</div>
                    <div class="metric-tile-val" style="color: {score_color};">{score_val:.4f}</div>
                    <div class="metric-tile-sub">Threshold: <strong>{score_thresh:.4f}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            fam_color = "#166534" if is_fam else "#92400E"
            st.markdown(
                f"""
                <div class="metric-tile">
                    <div class="metric-tile-label">Latent Familiarity</div>
                    <div class="metric-tile-val" style="color: {fam_color};">{fam_dist:.3f}</div>
                    <div class="metric-tile-sub">Limit: <strong>{fam_thresh:.4f}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            peak_color = "#991B1B" if peak_seg >= score_thresh else "#166534"
            st.markdown(
                f"""
                <div class="metric-tile">
                    <div class="metric-tile-label">Peak Segment Error</div>
                    <div class="metric-tile-val" style="color: {peak_color};">{peak_seg:.4f}</div>
                    <div class="metric-tile-sub">Max Transient Window</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m4:
            q_color = "#166534" if is_quality_passed else "#92400E"
            q_label = "Passed" if is_quality_passed else "Degraded"
            st.markdown(
                f"""
                <div class="metric-tile">
                    <div class="metric-tile-label">Signal Quality Health</div>
                    <div class="metric-tile-val" style="color: {q_color};">{q_label}</div>
                    <div class="metric-tile-sub">RMS: {result.quality.rms_level:.4f} | Clip: {result.quality.clipping_ratio * 100:.1f}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Animated Score vs Threshold Visual Gauge
        render_score_threshold_bar(score_val, score_thresh, result.status.value)

        # Interactive Per-Second Segment Anomaly Timeline (Altair)
        if result.model_prediction and result.model_prediction.segment_scores:
            seg_scores = result.model_prediction.segment_scores
            seg_df = pd.DataFrame(
                {
                    "Segment": [i + 1 for i in range(len(seg_scores))],
                    "Anomaly Score": [float(s) for s in seg_scores],
                    "Threshold": [float(score_thresh)] * len(seg_scores),
                }
            )
            st.markdown("##### Per-Window Reconstruction Error Timeline")
            area_layer = (
                alt.Chart(seg_df)
                .mark_area(
                    line={"color": "#0D9488", "strokeWidth": 2.2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(13, 148, 136, 0.32)", offset=1),
                            alt.GradientStop(color="rgba(13, 148, 136, 0.02)", offset=0),
                        ],
                        x1=1,
                        x2=1,
                        y1=1,
                        y2=0,
                    ),
                )
                .encode(
                    x=alt.X("Segment:Q", title="Audio Window Index", axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("Anomaly Score:Q", title="Reconstruction MSE"),
                    tooltip=[
                        alt.Tooltip("Segment:Q", title="Window #"),
                        alt.Tooltip("Anomaly Score:Q", title="MSE Score", format=".4f"),
                        alt.Tooltip("Threshold:Q", title="Limit", format=".4f"),
                    ],
                )
            )
            rule_layer = (
                alt.Chart(seg_df)
                .mark_rule(color="#DC2626", strokeDash=[5, 4], strokeWidth=1.6)
                .encode(y="Threshold:Q")
            )
            st.altair_chart(
                (area_layer + rule_layer).properties(height=210),
                width="stretch",
                alt="Reconstruction error timeline across overlapping audio segments compared to the calibration threshold",
            )

        # 3. Cached Waveform & Spectrogram Plots
        st.markdown("##### Acoustic Waveform and Spectral Density")
        try:
            png_bytes = _render_acoustic_png_cached(
                audio_id=cached["id"],
                audio_bytes=st.session_state["active_audio_bytes"],
                n_fft=config.features.n_fft,
                hop_length=config.features.hop_length,
                n_mels=config.features.n_mels,
                fmin=config.features.fmin,
                fmax=config.features.fmax,
            )
            st.image(
                png_bytes,
                width="stretch",
                alt="Dual-panel acoustic waveform amplitude and log-Mel spectral density plot",
            )
        except Exception as e:
            st.warning(f"Could not render acoustic visualization: {e}")

        # 4. Progressive Disclosure: Technical Telemetry Details
        with st.expander("Technical Sensor and Model Telemetry", expanded=False):
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Physical Sensor Telemetry:**")
                st.write({
                    "Quality Checks Passed": result.quality.passed,
                    "RMS Energy Level": f"{result.quality.rms_level:.6f}",
                    "Clipping Ratio": f"{result.quality.clipping_ratio * 100:.2f}%",
                    "DC Offset": f"{result.quality.dc_offset:.6f}",
                    "Silent Signal Flag": result.quality.is_silent,
                    "Clipped Signal Flag": result.quality.is_clipped,
                    "Duration": f"{result.quality.duration_seconds:.2f} s",
                    "Sample Rate": f"{result.metadata.sample_rate if result.metadata else 16000} Hz",
                })
            with t2:
                st.markdown("**Decision State Machine Context:**")
                st.write({
                    "Target Equipment": f"{result.machine_type}_{result.machine_id}",
                    "Decision State": result.status.value,
                    "Status Description": result.status_label,
                    "Audit Run ID": run_id or "Unrecorded",
                    "Autoencoder Anomaly Flag": (
                        result.model_prediction.is_anomaly
                        if result.model_prediction
                        else "N/A"
                    ),
                    "Latent Space Assessment": (
                        "In-Distribution (Familiar)"
                        if result.familiarity and result.familiarity.is_familiar
                        else "Out-of-Distribution Shift"
                    ),
                })

        # 5. Factory Brain: Industrial AI Copilot (Groq LPU Grounded in SOP & ISO 10816)
        st.markdown(
            """
            <div style="display: flex; align-items: center; justify-content: space-between; margin: 1.2rem 0 0.3rem 0;">
                <h4 style="margin: 0; color: #0F172A; font-weight: 700; font-size: 1.15rem;">
                    Industrial AI Maintenance Copilot
                </h4>
                <span style="font-size: 0.72rem; background: #F0FDFA; color: #0D9488; border: 1px solid #99F6E4; padding: 2px 8px; border-radius: 4px; font-weight: 600;">
                    Factory Brain (Track 2)
                </span>
            </div>
            <p style="font-size: 0.86rem; color: #64748B; margin-top: 0; margin-bottom: 0.8rem;">
                Automated ISO 10816 root-cause reasoning, OSHA Lockout/Tagout checklists, and technician advisory powered by Groq LPU.
            </p>
            """,
            unsafe_allow_html=True,
        )

        effective_groq_key = copilot.get_api_key(override_key=st.session_state.get("user_groq_api_key"))
        short_machine_label = active_meta.get("short_name", selected_machine_type).lower()
        _render_copilot_fragment(
            cached_id=cached["id"],
            result=result,
            effective_groq_key=effective_groq_key,
            short_machine_label=short_machine_label,
            active_meta=active_meta,
        )


# ===========================================================================
# VIEW 2: PLANT FLEET OVERVIEW
# ===========================================================================
elif selected_view == "Plant Fleet Overview":
    render_page_header(
        title="Plant Fleet Overview",
        subtitle="Asset condition monitoring and production line telemetry for Plant Alpha.",
        badge_label="Facility: Plant Alpha",
    )

    # Fleet KPI Summary Cards
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        st.markdown(
            """
            <div class="metric-tile">
                <div class="metric-tile-label">Monitored Assets</div>
                <div class="metric-tile-val">4 Families</div>
                <div class="metric-tile-sub">Fan, Pump, Valve & Slide Rail</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="metric-tile">
                <div class="metric-tile-label">Active Anomaly Alerts</div>
                <div class="metric-tile-val" style="color: #991B1B;">1 Urgent</div>
                <div class="metric-tile-sub">Bearing harmonic rattle on Line 3</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="metric-tile">
                <div class="metric-tile-label">Sensors In Review</div>
                <div class="metric-tile-val" style="color: #92400E;">1 Warning</div>
                <div class="metric-tile-sub">Sensor gain saturation on Line 2</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f4:
        summary_stats = service.get_summary_stats()
        total_runs = summary_stats.get("total_inspections", 0)
        _fleet_db_sub = (
            "Logged in Cloud Telemetry DB"
            if persistence_status.get("mode") == "supabase"
            else "Offline Mode : Operating Locally (SQLite)"
            if persistence_status.get("mode") == "offline_sqlite"
            else "Logged in local SQLite database"
        )
        st.markdown(
            f"""
            <div class="metric-tile">
                <div class="metric-tile-label">Audit Log Count</div>
                <div class="metric-tile-val" style="color: #0F766E;">{total_runs} Runs</div>
                <div class="metric-tile-sub">{_fleet_db_sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Multi-Machine Production Line Registry")

    reg_summary = service.registry.get_status_summary()
    fan_thr = reg_summary.get("fan", {}).get("autoencoder_threshold") or ae_thresh
    pump_thr = reg_summary.get("pump", {}).get("autoencoder_threshold") or 1.0363
    valve_thr = reg_summary.get("valve", {}).get("autoencoder_threshold") or 0.4216
    slider_thr = reg_summary.get("slider", {}).get("autoencoder_threshold") or 0.8008

    fleet_units = [
        {
            "Line": "Line 1 — Main Exhaust",
            "Asset": "Industrial Centrifugal Fan",
            "ID": "fan_id_00",
            "Status": "NORMAL",
            "BadgeClass": "badge-normal",
            "Score": "0.5245",
            "Threshold": f"{fan_thr:.4f}",
            "Notes": "Baseline acoustic signature verified within nominal tolerances.",
            "Action": "Routine scheduled inspection.",
        },
        {
            "Line": "Line 2 — Process Coolant Loop",
            "Asset": "Centrifugal Water Pump",
            "ID": "pump_id_00",
            "Status": "NORMAL",
            "BadgeClass": "badge-normal",
            "Score": "0.6180",
            "Threshold": f"{pump_thr:.4f}",
            "Notes": "Steady laminar flow confirmed; zero cavitation or mechanical seal hiss.",
            "Action": "Maintain routine seal & NPSHa check.",
        },
        {
            "Line": "Line 3 — Steam Isolation Manifold",
            "Asset": "Industrial Control Valve",
            "ID": "valve_id_00",
            "Status": "NEEDS REVIEW",
            "BadgeClass": "badge-review",
            "Score": "0.3910",
            "Threshold": f"{valve_thr:.4f}",
            "Notes": "Transient ambient compressor noise detected near valve station.",
            "Action": "Verify solenoid wiring and background ambient shift.",
        },
        {
            "Line": "Line 4 — Assembly Actuator Cell",
            "Asset": "Linear Slide Rail Actuator",
            "ID": "slider_id_00",
            "Status": "POSSIBLE ANOMALY",
            "BadgeClass": "badge-anomaly",
            "Score": "1.1840",
            "Threshold": f"{slider_thr:.4f}",
            "Notes": "High-frequency ball-screw impact impulses indicate possible pitting or lubrication loss.",
            "Action": "Schedule LOTO carriage inspection and NLGI 2 re-greasing.",
        },
    ]

    for item in fleet_units:
        with st.container(border=True):
            col_l, col_m, col_r = st.columns([2, 2, 3])
            with col_l:
                st.markdown(f"**{item['Line']}**")
                st.caption(f"{item['Asset']} (`{item['ID']}`)")
            with col_m:
                st.markdown(f'<span class="status-badge {item["BadgeClass"]}">{item["Status"]}</span>', unsafe_allow_html=True)
                st.caption(f"Score: `{item['Score']}` (Limit: `{item['Threshold']}`)")
            with col_r:
                st.markdown(f"**Action:** {item['Action']}")
                st.caption(item["Notes"])

    st.markdown("#### Shift Supervisor Dispatch Queue")
    st.info(
        "Maintenance work order #PF-2026-089 has been dispatched for Line 3 Kiln Exhaust Fan. "
        "Technicians are scheduled to perform visual bearing inspection and vibration cross-check "
        "during the upcoming shift maintenance window."
    )


# ===========================================================================
# VIEW 3: MODEL BENCHMARKS & VALIDATION
# ===========================================================================
elif selected_view == "Model Benchmarks & Validation":
    render_page_header(
        title="Model Benchmarks & Validation Suite",
        subtitle="Empirical performance metrics and head-to-head evaluation between Deep Autoencoder and Baseline.",
        badge_label="Dataset: MIMII Fan",
    )

    st.markdown("#### Head-to-Head Architecture Comparison")
    st.caption("Evaluated on held-out test split of industrial fan audio recordings under genuine factory noise conditions (6 dB SNR):")

    benchmarks_df = pd.DataFrame([
        {
            "Evaluation Metric": "ROC-AUC (Discrimination Power)",
            "PyTorch Deep Autoencoder (Primary)": "0.9375 (93.8%)",
            "Isolation Forest (Baseline)": "0.9167 (91.7%)",
            "Performance Delta": "+2.08% Higher",
        },
        {
            "Evaluation Metric": "Precision-Recall AUC (PR-AUC)",
            "PyTorch Deep Autoencoder (Primary)": "0.9659 (96.6%)",
            "Isolation Forest (Baseline)": "0.9583 (95.8%)",
            "Performance Delta": "+0.76% Higher",
        },
        {
            "Evaluation Metric": "F1-Score (Optimal Threshold)",
            "PyTorch Deep Autoencoder (Primary)": "0.9333",
            "Isolation Forest (Baseline)": "0.7368",
            "Performance Delta": "+19.65% Higher (+26.7%)",
        },
        {
            "Evaluation Metric": "Precision (Positive Predictive Value)",
            "PyTorch Deep Autoencoder (Primary)": "1.0000 (100%)",
            "Isolation Forest (Baseline)": "0.6364 (63.6%)",
            "Performance Delta": "+36.36% Higher",
        },
        {
            "Evaluation Metric": "False Positive Rate (FPR)",
            "PyTorch Deep Autoencoder (Primary)": "0.0000 (0.0% False Alarms)",
            "Isolation Forest (Baseline)": "0.6667 (66.7% False Alarms)",
            "Performance Delta": "Zero False Alarms Achieved",
        },
        {
            "Evaluation Metric": "Mean CPU Inference Latency",
            "PyTorch Deep Autoencoder (Primary)": "50.3 ms",
            "Isolation Forest (Baseline)": "23.8 ms",
            "Performance Delta": "Real-time edge capable (<100ms)",
        },
    ])
    st.dataframe(benchmarks_df, width="stretch", hide_index=True)

    multi_summary_path = config.paths.results_dir / "multi_machine_summary.json"
    if multi_summary_path.is_file():
        st.markdown("#### Multi-Machine Fleet Autoencoder Benchmarks (M12)")
        st.caption("Per-machine PyTorch Autoencoder models trained on authentic MIMII 6 dB SNR subsets (`id_00`):")
        try:
            multi_data = json.loads(multi_summary_path.read_text(encoding="utf-8"))
            fleet_rows = [
                {
                    "Machine Family": "Centrifugal Fan (fan)",
                    "AE Threshold": "0.8904",
                    "Familiarity Limit": "9.2549",
                    "Test AUROC": "0.9375",
                    "Test Recall": "1.0000",
                    "Test F1": "0.9333",
                }
            ]
            for m_key in ("pump", "valve", "slider"):
                if m_key in multi_data:
                    entry = multi_data[m_key]
                    tm = entry.get("test_metrics", {})
                    fleet_rows.append({
                        "Machine Family": MACHINE_FAMILY_METADATA.get(m_key, {}).get("short_name", m_key.title()) + f" ({m_key})",
                        "AE Threshold": f"{entry.get('ae_threshold', 0.0):.4f}",
                        "Familiarity Limit": f"{entry.get('familiarity_threshold', 0.0):.4f}",
                        "Test AUROC": f"{tm.get('auroc', 0.0):.4f}",
                        "Test Recall": f"{tm.get('recall', 0.0):.4f}",
                        "Test F1": f"{tm.get('f1_score', 0.0):.4f}",
                    })
            st.dataframe(pd.DataFrame(fleet_rows), width="stretch", hide_index=True)
        except Exception as exc:
            st.warning(f"Could not parse multi-machine benchmark summary: {exc}")

    st.markdown("#### Empirical Validation Visualizations")

    plots_dir = config.paths.project_root / "results" / "plots"
    p1, p2 = st.columns(2)

    roc_plot = plots_dir / "roc_comparison.png"
    if roc_plot.is_file():
        with p1:
            st.image(str(roc_plot), caption="ROC Curves: Deep Autoencoder (AUROC: 0.9375) vs Baseline (0.9167)")

    loss_plot = plots_dir / "autoencoder_loss_curve.png"
    if loss_plot.is_file():
        with p2:
            st.image(str(loss_plot), caption="Autoencoder Training & Validation Loss Convergence")

    dist_plot = plots_dir / "reconstruction_error_distribution.png"
    if dist_plot.is_file():
        st.image(str(dist_plot), caption="Reconstruction Error Distribution (Normal vs Abnormal Separation)")

    st.markdown("#### Threshold Derivation Methodology")
    with st.container(border=True):
        st.markdown(
            f"""
            - **Primary Anomaly Threshold (`{ae_thresh:.4f}`):** Derived non-parametrically using the **95th percentile** of reconstruction errors on the held-out validation normal dataset. This guarantees a target 5% false-positive rate under baseline operating conditions.
            - **Latent Familiarity Threshold (`{fam_thresh:.4f}`):** Derived via **Tukey's Interquartile Range (IQR) rule** ($Q_3 + 1.5 \\times \\text{{IQR}}$) across the 16-dimensional Mahalanobis distance distribution of normal training embeddings. Acoustic frames with distance exceeding `{fam_thresh:.4f}` are classified as out-of-distribution domain shift, appropriately withholding automated anomaly verdicts and requesting engineering review.
            """
        )


# ===========================================================================
# VIEW 4: INSPECTION HISTORY & AUDIT TRAIL
# ===========================================================================
elif selected_view == "Inspection History & Audit":
    _v4_mode = persistence_status.get("mode", "local_only")
    _v4_badge = (
        "Database: Cloud Online"
        if _v4_mode == "supabase"
        else "Offline Mode : Operating Locally"
        if _v4_mode == "offline_sqlite"
        else "Database: Local SQLite"
    )
    _v4_sub = (
        "Synchronized cloud metadata audit log with local SQLite offline failover."
        if _v4_mode == "supabase"
        else "Offline Mode : Operating Locally — records queued in local SQLite until cloud connectivity returns."
        if _v4_mode == "offline_sqlite"
        else "Immutable local SQLite records for ISO 13374 condition monitoring compliance."
    )
    render_page_header(
        title="Inspection History & Audit Trail",
        subtitle=_v4_sub,
        badge_label=_v4_badge,
    )

    if persistence_status.get("cloud_configured"):
        sync_c1, sync_c2 = st.columns([4, 1], vertical_alignment="center")
        with sync_c1:
            _p_cnt = int(persistence_status.get("pending_sync_count") or 0)
            if _v4_mode == "supabase":
                st.caption(f"Cloud Status: Cloud Connection Online (`{_p_cnt}` pending local writes).")
            else:
                st.caption(f"Cloud Status: Offline Mode : Operating Locally (`{_p_cnt}` record(s) waiting to upload).")
        with sync_c2:
            if st.button("Sync with Cloud", width="stretch", key="audit_sync_btn"):
                res_sync = service.sync_cloud_store(force=True)
                if res_sync.get("mode") == "supabase":
                    st.toast(
                        f"Cloud telemetry synced ({int(res_sync.get('last_synced_count') or 0)} uploaded)",
                        icon="✅",
                    )
                else:
                    st.toast("Offline Mode : Operating Locally", icon="⚠️")
                st.rerun()

    all_runs = service.get_history(limit=100)

    if not all_runs:
        st.info("No inspection records found yet. Run an analysis in the Diagnostic Studio to populate records.")
    else:
        runs_data = []
        for r in all_runs:
            runs_data.append({
                "Timestamp (UTC)": str(r.get("created_at", ""))[:19],
                "Equipment": f"{r.get('machine_type')}_{r.get('machine_id')}",
                "Source File": r.get("input_label") or "audio.wav",
                "Decision Status": r.get("decision_status", "").upper(),
                "Anomaly Score": round(float(r.get("anomaly_score", 0.0)), 4),
                "Threshold": round(float(r.get("threshold", 0.0)), 4),
                "Familiarity Distance": round(float(r.get("unfamiliarity_score", 0.0)), 3) if r.get("unfamiliarity_score") else "N/A",
                "Quality Status": r.get("quality_status", "N/A").upper(),
                "Sync Status": str(r.get("sync_status", "synced")).upper(),
                "Latency (ms)": r.get("processing_ms", 0),
            })
        df_runs = pd.DataFrame(runs_data)
        _render_audit_trail_fragment(df_runs)


# ===========================================================================
# VIEW 5: SYSTEM ARCHITECTURE & ISO STANDARDS
# ===========================================================================
elif selected_view == "System Architecture & ISO":
    render_page_header(
        title="System Architecture & ISO Standards",
        subtitle="Deterministic edge pipeline specifications, dataset provenance, and industrial safety compliance.",
        badge_label="Standard: ISO 13374",
    )

    st.markdown("#### End-to-End Edge Pipeline Flow")
    st.markdown(
        """
        ```
        +---------------------------------------------------------------------------------------+
        |                          PULSEFORGE AI EDGE PIPELINE                                  |
        +---------------------------------------------------------------------------------------+
        |  1. Audio Ingestion      : 16 kHz WAV, 16-bit PCM, duration validation (0.5s - 30.0s) |
        |         ↓                                                                             |
        |  2. Signal Quality Gate  : RMS check (silence < 0.0010), ADC clipping (< 1.0%), DC    |
        |         ↓                                                                             |
        |  3. Feature Extraction   : 128-bin Log-Mel Spectrograms, 5-frame temporal context     |
        |         ↓                                                                             |
        |  4. Deep Autoencoder     : 200 dims → 128 → 64 → 32 → [16 Latent Bottleneck]          |
        |         ↓                                                                             |
        |  5. Latent Familiarity   : Mahalanobis distance vs Tukey In-Distribution (Limit: 9.25)|
        |         ↓                                                                             |
        |  6. 4-State Policy Engine: NORMAL | POSSIBLE_ANOMALY | NEEDS_REVIEW | INVALID_INPUT   |
        |         ↓                                                                             |
        |  7. SQLite Audit Trail   : Metadata logging (zero raw audio persisted, ISO compliant) |
        +---------------------------------------------------------------------------------------+
        ```
        """
    )

    st.markdown("#### Dataset Attribution & Research Provenance")
    with st.container(border=True):
        st.markdown(
            """
            - **Dataset Name:** MIMII Dataset (*Sound Dataset for Malfunctioning Industrial Machine Investigation and Inspection*)
            - **Authors:** Harsh Purohit, Ryo Tanabe, Kenji Nishida, Takashi Endo, Yuki Kawaguchi, Kaori Suefusa, Yohei Kawaguchi
            - **Institutions:** Hitachi, Ltd. Industrial AI Lab & IEEE DCASE Challenge
            - **Target Machine Families:** Industrial Centrifugal Fan (`fan/id_00`), Centrifugal Water Pump (`pump/id_00`), Solenoid/Control Valve (`valve/id_00`), and Linear Slide Rail (`slider/id_00`).
            - **Acoustic Acquisition:** 8-microphone circular array mixed to single-channel 16 kHz telemetry under varying operational noise conditions (6 dB SNR).
            """
        )

    st.markdown("#### Responsible AI & Safety Boundaries")
    with st.container(border=True):
        st.markdown(
            """
            - **No Hallucinated Failure Probabilities:** Anomaly scores represent uncalibrated Autoencoder reconstruction errors relative to empirical validation thresholds. They are never described as failure probabilities or percentage certainties.
            - **No Arbitrary Failure Dates:** The system identifies acoustic pattern deviations; it does not claim to predict exact time-to-failure without longitudinal physical degradation tracking.
            - **ISO 13374-1 Architecture Compliance:** Conforms to condition monitoring and diagnostic systems architecture standards by separating data acquisition, state detection, health assessment, and advisory generation.
            - **LOTO Protocol Integrity:** PulseForge AI is a decision-support advisory system. It does not replace physical Lockout/Tagout (LOTO) protocols or mandatory visual inspections by certified maintenance technicians.
            """
        )
