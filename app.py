"""Streamlit dashboard for MDC Dataset Quality & Bias Auditor."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from mdc_audit.auditor import (
    audit_audio_directory,
    audit_metadata,
    generate_markdown_report,
    load_metadata_tsv,
)
from mdc_audit.sample_data import create_sample_dataset

st.set_page_config(
    page_title="MDC Dataset Quality & Bias Auditor",
    page_icon="🎙️",
    layout="wide",
)

st.title("🎙️ MDC Dataset Quality & Bias Auditor")
st.caption(
    "Deterministic demographic balance & audio health auditing for **Mozilla Data Collective** speech datasets (`No AI`)."
)

with st.sidebar:
    st.header("Dataset Input")
    mode = st.radio(
        "Choose input source:",
        ["Load Built-in Sample Dataset", "Upload Metadata TSV/CSV", "Local Folder Path"],
    )
    dataset_name = st.text_input("Dataset Name", value="Mozilla Data Collective Sample")
    license_name = st.text_input("Dataset License", value="CC0-1.0 / Verify on MDC")
    max_audio_files = st.slider("Max audio clips to scan", 10, 500, 100, step=10)

    st.divider()
    st.header("Warning Thresholds")
    gender_imbalance_threshold = st.slider(
        "Gender imbalance threshold",
        min_value=0.50,
        max_value=1.00,
        value=0.70,
        step=0.01,
        format="%.0f%%",
        help="Warn when the most represented labeled gender exceeds this share.",
    )
    clipping_threshold = st.slider(
        "Clipping threshold",
        min_value=0.80,
        max_value=1.00,
        value=0.99,
        step=0.01,
        format="%.2f",
        help="Flag an audio clip when its peak amplitude reaches this value.",
    )
    silence_threshold = st.slider(
        "Silence threshold",
        min_value=0.00,
        max_value=1.00,
        value=0.50,
        step=0.05,
        format="%.0f%%",
        help="Warn when at least this proportion of an audio clip is silence.",
    )

meta_df: pd.DataFrame | None = None
audio_dir_path: Path | None = None

if mode == "Load Built-in Sample Dataset":
    sample_root = Path(tempfile.gettempdir()) / "mdc_audit_sample"
    if not (sample_root / "validated.tsv").exists():
        create_sample_dataset(sample_root)
    meta_df = load_metadata_tsv(sample_root / "validated.tsv")
    audio_dir_path = sample_root / "clips"
    st.sidebar.success("Loaded 24 synthetic MDC clips.")

elif mode == "Upload Metadata TSV/CSV":
    uploaded = st.sidebar.file_uploader("Upload `validated.tsv` or `.csv`", type=["tsv", "csv"])
    if uploaded is not None:
        sep = "\t" if uploaded.name.lower().endswith(".tsv") else ","
        meta_df = pd.read_csv(uploaded, sep=sep, low_memory=False)
    local_audio = st.sidebar.text_input("Optional local audio folder path", value="")
    if local_audio.strip():
        candidate = Path(local_audio.strip())
        if candidate.is_dir():
            audio_dir_path = candidate
        else:
            st.sidebar.warning("Audio folder path not found.")

else:
    tsv_input = st.sidebar.text_input("Path to metadata TSV/CSV", value="")
    audio_input = st.sidebar.text_input("Path to audio clips folder", value="")
    if tsv_input.strip() and Path(tsv_input.strip()).is_file():
        meta_df = load_metadata_tsv(tsv_input.strip())
    if audio_input.strip() and Path(audio_input.strip()).is_dir():
        audio_dir_path = Path(audio_input.strip())

if meta_df is None and audio_dir_path is None:
    st.info("Select **Load Built-in Sample Dataset** or provide your Mozilla Data Collective files in the sidebar.")
    st.stop()

meta_result = (
    audit_metadata(meta_df, gender_imbalance_threshold=gender_imbalance_threshold)
    if meta_df is not None
    else None
)
audio_result = (
    audit_audio_directory(
        audio_dir_path,
        max_files=max_audio_files,
        clip_threshold=clipping_threshold,
        silence_warn_ratio=silence_threshold,
    )
    if audio_dir_path is not None
    else None
)

# Top KPI row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Metadata Clips", meta_result.total_clips if meta_result else "N/A")
col2.metric(
    "Unique Speakers",
    meta_result.unique_speakers if (meta_result and meta_result.unique_speakers is not None) else "N/A",
)
col3.metric(
    "Audio Files Scanned", audio_result.files_scanned if audio_result else 0
)
col4.metric(
    "Clipped / High-Silence",
    f"{audio_result.clipped_files} / {audio_result.high_silence_files}" if audio_result else "N/A",
)

# Warnings banner
all_warnings = []
if meta_result:
    all_warnings.extend(meta_result.warnings)
if audio_result:
    all_warnings.extend(audio_result.warnings)

if all_warnings:
    with st.expander(f"⚠️ {len(all_warnings)} Quality & Balance Warning(s)", expanded=True):
        for w in all_warnings:
            st.warning(w)
else:
    st.success("✅ No major demographic or audio quality warnings detected.")

tab_demo, tab_audio, tab_report = st.tabs(
    ["📊 Demographic Balance", "🔊 Audio Health", "📝 Markdown Report"]
)

with tab_demo:
    if meta_result is None:
        st.info("No metadata file loaded.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            if meta_result.gender_distribution:
                fig_g = px.pie(
                    names=list(meta_result.gender_distribution.keys()),
                    values=list(meta_result.gender_distribution.values()),
                    title="Gender Distribution",
                    hole=0.4,
                )
                st.plotly_chart(fig_g, use_container_width=True)
        with c2:
            if meta_result.age_distribution:
                fig_a = px.bar(
                    x=list(meta_result.age_distribution.keys()),
                    y=list(meta_result.age_distribution.values()),
                    title="Age Distribution",
                    labels={"x": "Age Group", "y": "Clips"},
                )
                st.plotly_chart(fig_a, use_container_width=True)
        with c3:
            if meta_result.accent_distribution:
                fig_ac = px.bar(
                    x=list(meta_result.accent_distribution.values()),
                    y=list(meta_result.accent_distribution.keys()),
                    orientation="h",
                    title="Top Accents",
                    labels={"x": "Clips", "y": "Accent"},
                )
                st.plotly_chart(fig_ac, use_container_width=True)

        if meta_df is not None:
            st.subheader("Metadata Preview")
            st.dataframe(meta_df.head(20), use_container_width=True)

with tab_audio:
    if audio_result is None or not audio_result.file_metrics:
        st.info("No audio clips scanned.")
    else:
        audio_df = pd.DataFrame([vars(m) for m in audio_result.file_metrics])
        c1, c2 = st.columns(2)
        with c1:
            fig_dur = px.histogram(
                audio_df, x="duration_sec", nbins=20, title="Clip Duration Distribution (sec)"
            )
            st.plotly_chart(fig_dur, use_container_width=True)
        with c2:
            fig_sil = px.histogram(
                audio_df, x="silence_ratio", nbins=20, title="Silence Ratio Distribution"
            )
            st.plotly_chart(fig_sil, use_container_width=True)

        st.subheader("Per-Clip Audio Metrics")
        st.dataframe(audio_df, use_container_width=True)

with tab_report:
    md_report = generate_markdown_report(
        dataset_name=dataset_name,
        meta=meta_result,
        audio=audio_result,
        license_name=license_name,
    )
    st.download_button(
        label="⬇️ Download Markdown Report",
        data=md_report,
        file_name="mdc_audit_report.md",
        mime="text/markdown",
    )
    st.markdown(md_report)
