"""Streamlit dashboard for MDC Dataset Quality & Bias Auditor."""

from __future__ import annotations

import atexit
import io
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import soundfile as sf
import streamlit as st

from mdc_audit import __version__
from mdc_audit.audio_preview import list_flagged_wav_clips, read_wav_preview
from mdc_audit.auditor import (
    adapt_metadata,
    audit_audio_directory,
    audit_metadata,
    generate_csv_report,
    generate_dataset_card,
    generate_html_report,
    generate_json_report,
    generate_markdown_report,
    generate_quarantine_csv,
    load_metadata_tsv,
)
from mdc_audit.sample_data import create_sample_dataset
from mdc_audit.spectrum import (
    SUPPORTED_INSPECTION_EXTENSIONS,
    build_spectrogram_figure,
    describe_cutoff,
    inspect_audio_clip,
    list_audio_clips,
)
from mdc_audit.zip_bundle import safe_extract_zip_bundle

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
        [
            "Load Built-in Sample Dataset",
            "Upload Metadata TSV/CSV",
            "Upload ZIP Dataset",
            "Local Folder Path",
        ],
    )
    dataset_name = st.text_input("Dataset Name", value="Mozilla Data Collective Sample")
    license_name = st.text_input("Dataset License", value="CC0-1.0 / Verify on MDC")
    max_audio_files = st.slider("Max audio clips to scan", 10, 500, 100, step=10)
    snr_threshold_db = st.slider("Noisy-clip SNR threshold (dB)", 0.0, 40.0, 20.0, step=1.0)

    st.divider()
    st.header("Warning Thresholds")
    gender_imbalance_percent = st.slider(
        "Gender imbalance threshold (%)", 50, 100, 70, step=1,
        help="Warn when one labeled gender exceeds this percentage of labeled clips.",
    )
    clipping_threshold = st.slider(
        "Audio clipping peak threshold", 0.80, 1.00, 0.99, step=0.01,
        format="%.2f",
        help="Flag audio with a peak amplitude at or above this threshold.",
    )
    silence_percent = st.slider(
        "High-silence threshold (%)", 0, 100, 50, step=5,
        help="Warn when at least this percentage of a clip is silent.",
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
        meta_df = adapt_metadata(pd.read_csv(uploaded, sep=sep, low_memory=False))
    local_audio = st.sidebar.text_input("Optional local audio folder path", value="")
    if local_audio.strip():
        candidate = Path(local_audio.strip())
        if candidate.is_dir():
            audio_dir_path = candidate
        else:
            st.sidebar.warning("Audio folder path not found.")

elif mode == "Upload ZIP Dataset":
    uploaded_zip = st.sidebar.file_uploader(
        "Upload dataset `.zip` (`validated.tsv` + audio clips)",
        type=["zip"],
    )
    if uploaded_zip is not None:
        zip_bytes = uploaded_zip.getvalue()
        zip_signature = (uploaded_zip.name, len(zip_bytes), hash(zip_bytes))
        cached = st.session_state.get("mdc_zip_bundle")
        if not cached or cached.get("sig") != zip_signature or not Path(cached["root"]).is_dir():
            if cached and cached.get("root"):
                shutil.rmtree(cached["root"], ignore_errors=True)
            extract_dir = Path(tempfile.mkdtemp(prefix="mdc_zip_"))
            atexit.register(shutil.rmtree, extract_dir, True)
            try:
                bundle = safe_extract_zip_bundle(io.BytesIO(zip_bytes), extract_dir)
            except ValueError as exc:
                shutil.rmtree(extract_dir, ignore_errors=True)
                st.session_state.pop("mdc_zip_bundle", None)
                st.sidebar.error(f"Invalid ZIP bundle: {exc}")
                bundle = None
            if bundle is not None:
                st.session_state["mdc_zip_bundle"] = {
                    "sig": zip_signature,
                    "root": str(bundle.root_dir),
                    "metadata": str(bundle.metadata_path) if bundle.metadata_path else None,
                    "audio": str(bundle.audio_dir) if bundle.audio_dir else None,
                    "files": bundle.extracted_files,
                }
        cached = st.session_state.get("mdc_zip_bundle")
        if cached and cached.get("sig") == zip_signature:
            meta_str = cached.get("metadata")
            if meta_str:
                meta_file = Path(meta_str)
                if meta_file.suffix.lower() == ".csv":
                    meta_df = adapt_metadata(pd.read_csv(meta_file, low_memory=False))
                else:
                    meta_df = load_metadata_tsv(meta_file)
            if cached.get("audio"):
                audio_dir_path = Path(cached["audio"])
            st.sidebar.success(f"Extracted {cached['files']} file(s) from ZIP archive.")

else:
    tsv_input = st.sidebar.text_input("Path to metadata TSV/CSV", value="")
    audio_input = st.sidebar.text_input("Path to audio clips folder", value="")
    if tsv_input.strip() and Path(tsv_input.strip()).is_file():
        meta_df = load_metadata_tsv(tsv_input.strip())
    if audio_input.strip() and Path(audio_input.strip()).is_dir():
        audio_dir_path = Path(audio_input.strip())

st.sidebar.divider()
st.sidebar.caption(f"MDC Audit v{__version__}")
st.sidebar.caption(
    "License reminder: verify each dataset's license on Mozilla Data Collective before use."
)

if meta_df is None and audio_dir_path is None:
    st.info("Select **Load Built-in Sample Dataset** or provide your Mozilla Data Collective files in the sidebar.")
    st.stop()

meta_result = (
    audit_metadata(meta_df, gender_imbalance_threshold=gender_imbalance_percent / 100)
    if meta_df is not None
    else None
)
audio_result = (
    audit_audio_directory(
        audio_dir_path,
        max_files=max_audio_files,
        metadata=meta_df,
        snr_threshold_db=snr_threshold_db,
        clip_threshold=clipping_threshold,
        silence_warn_ratio=silence_percent / 100,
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

# --- Spectrogram & Frequency-Cutoff Inspector (Issue #50) ---
@st.cache_data(show_spinner=False)
def _cached_inspection(path_str: str, size: int, mtime_ns: int, max_seconds: float):
    # size and mtime_ns only invalidate the cache when the file changes.
    return inspect_audio_clip(path_str, max_seconds=max_seconds)


def _inspect_path(path: Path, max_seconds: float):
    try:
        stat = path.stat()
    except OSError:
        return inspect_audio_clip(path, max_seconds=max_seconds)
    return _cached_inspection(str(path), stat.st_size, stat.st_mtime_ns, max_seconds)


def _cutoff_row(relative_name: str, inspection) -> dict:
    cutoff = inspection.cutoff
    return {
        "clip": relative_name,
        "status": inspection.status,
        "sample_rate": inspection.sample_rate,
        "nyquist_hz": round(cutoff.nyquist_hz, 1) if cutoff else None,
        "cutoff_hz": cutoff.cutoff_hz if cutoff else None,
        "cutoff_ratio": cutoff.cutoff_ratio if cutoff else None,
        "low_bandwidth": bool(cutoff.is_low_bandwidth) if cutoff else False,
        "likely_source_rate": cutoff.likely_source_sample_rate if cutoff else None,
    }


def render_spectrogram_inspector(audio_dir: Path | None) -> None:
    """Spectrogram heatmap and frequency-cutoff checks inside the Audio Health tab."""
    st.divider()
    st.subheader("Spectrogram & Frequency-Cutoff Inspector")
    st.caption(
        "Log-magnitude STFT spectrograms reveal upsampled low-bandwidth audio "
        "(for example 8 kHz phone audio saved as 48 kHz) that looks valid by sample rate alone."
    )

    clips: list[Path] = list_audio_clips(audio_dir, limit=max_audio_files) if audio_dir else []
    uploaded_clip = st.file_uploader(
        "Or upload a single audio clip to inspect",
        type=[ext.lstrip(".") for ext in sorted(SUPPORTED_INSPECTION_EXTENSIONS)],
        key="spectrum_upload",
    )

    temp_path: Path | None = None
    if uploaded_clip is not None:
        suffix = Path(uploaded_clip.name).suffix.lower()
        if suffix not in SUPPORTED_INSPECTION_EXTENSIONS:
            suffix = ".wav"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(uploaded_clip.getbuffer())
            temp_path = Path(tmp.name)
        selected_path = temp_path
    elif clips:
        labels = [p.relative_to(audio_dir).as_posix() if audio_dir else p.name for p in clips]
        choice = st.selectbox("Clip to inspect", labels, key="spectrum_clip")
        selected_path = clips[labels.index(choice)]
    else:
        st.info("No audio clips available. Load a clips folder or upload a single clip.")
        return

    max_seconds = st.slider(
        "Max seconds to analyse per clip", 5, 120, 30, step=5, key="spectrum_max_seconds"
    )
    try:
        inspection = _inspect_path(selected_path, float(max_seconds))
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    display_name = uploaded_clip.name if uploaded_clip is not None else selected_path.name

    if inspection.status != "ok":
        st.warning(f"{display_name}: {inspection.message or 'Clip could not be analysed.'}")
    else:
        cutoff = inspection.cutoff
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sample Rate", f"{inspection.sample_rate} Hz")
        m2.metric("Nyquist", f"{cutoff.nyquist_hz:.0f} Hz")
        m3.metric(
            "Estimated Cutoff",
            f"{cutoff.cutoff_hz:.0f} Hz" if cutoff.cutoff_hz is not None else "None",
        )
        m4.metric(
            "Likely Source Rate",
            f"{cutoff.likely_source_sample_rate} Hz" if cutoff.likely_source_sample_rate else "—",
        )
        verdict = describe_cutoff(inspection)
        if cutoff.is_low_bandwidth:
            st.warning(f"⚠️ {display_name}: {verdict}")
        else:
            st.success(f"✅ {display_name}: {verdict}")
        if inspection.message:
            st.caption(inspection.message)
        inspection.filename = display_name
        st.plotly_chart(
            build_spectrogram_figure(inspection),
            width="stretch",
            key=f"spectrum_heatmap_{display_name}",
        )
        with st.expander("Average spectrum"):
            spectrum_df = pd.DataFrame(
                {
                    "frequency_hz": inspection.spectrogram.frequencies_hz,
                    "level_db": cutoff.average_spectrum_db,
                }
            )
            st.line_chart(spectrum_df, x="frequency_hz", y="level_db")

    if clips and st.checkbox(
        f"Scan all {len(clips)} listed clip(s) for low-bandwidth rolloff", key="spectrum_scan_all"
    ):
        rows = []
        progress = st.progress(0.0)
        for index, clip in enumerate(clips, start=1):
            rows.append(
                _cutoff_row(
                    clip.relative_to(audio_dir).as_posix() if audio_dir else clip.name,
                    _inspect_path(clip, float(max_seconds)),
                )
            )
            progress.progress(index / len(clips))
        progress.empty()
        scan_df = pd.DataFrame(rows)
        flagged = int(scan_df["low_bandwidth"].sum())
        st.metric("Low-Bandwidth Clips", f"{flagged} / {len(scan_df)}")
        st.dataframe(scan_df, use_container_width=True)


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
        render_spectrogram_inspector(audio_dir_path)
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

        st.metric("Noisy Clips (SNR below threshold)", audio_result.noisy_files)
        st.subheader("Per-Clip Audio Metrics")
        st.dataframe(audio_df, use_container_width=True)

        # Duration-weighted demographic balance
        if audio_result.gender_duration_hours or audio_result.accent_duration_hours:
            st.divider()
            st.subheader("Duration-Weighted Demographic Balance")

            col_gender, col_accent = st.columns(2)

            with col_gender:
                if audio_result.gender_duration_hours:
                    gender_df = pd.DataFrame(
                        list(audio_result.gender_duration_hours.items()),
                        columns=["Gender", "Hours"],
                    )
                    fig_gender = px.bar(
                        gender_df,
                        x="Gender",
                        y="Hours",
                        title="Audio Hours by Gender",
                        text_auto=".4f",
                    )
                    st.plotly_chart(fig_gender, use_container_width=True)

            with col_accent:
                if audio_result.accent_duration_hours:
                    accent_df = pd.DataFrame(
                        list(audio_result.accent_duration_hours.items()),
                        columns=["Accent", "Hours"],
                    )
                    fig_accent = px.bar(
                        accent_df,
                        x="Accent",
                        y="Hours",
                        title="Audio Hours by Accent",
                        text_auto=".4f",
                    )
                    st.plotly_chart(fig_accent, use_container_width=True)
        st.subheader("Preview Flagged WAV Clips")
        flagged_clips = list_flagged_wav_clips(
            audio_dir_path,
            audio_result.file_metrics,
            silence_percent / 100,
        )
        if flagged_clips:
            selected_flagged = st.selectbox(
                "Select a clipped or high-silence WAV clip to play",
                flagged_clips,
                format_func=lambda clip: f"{clip.relative_name} ({', '.join(clip.reasons)})",
                key="flagged_audio_preview",
            )
            try:
                st.audio(read_wav_preview(selected_flagged.path), format="audio/wav")
            except (OSError, ValueError) as exc:
                st.warning(f"Unable to play {selected_flagged.relative_name}: {exc}")
        else:
            st.info("No playable flagged WAV clips found in the audited audio folder.")

        st.divider()
        st.subheader("Audio Waveform Visualizer")
        available_clips = sorted(
            path
            for path in audio_dir_path.iterdir()
            if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}
        ) if audio_dir_path and audio_dir_path.is_dir() else []


        if available_clips:
            selected_clip = st.selectbox(
                "Select an audio clip",
                available_clips,
                format_func=lambda path: path.name,
                key="audio_waveform_clip_selector",
            )

            try:
                audio_data, sample_rate = sf.read(
                    selected_clip, always_2d=True
                )

                waveform = audio_data.mean(axis=1)

                time_axis = np.arange(len(waveform)) / sample_rate
                fig_wave = go.Figure()

                fig_wave.add_trace(
                    go.Scatter(
                        x=time_axis,
                        y=waveform,
                        mode="lines",
                        name="Amplitude",
                    )
                )

                # Clipping threshold lines
                fig_wave.add_hline(
                    y=0.99,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="+0.99",
                )
                fig_wave.add_hline(
                    y=-0.99,
                    line_dash="dash",
                    line_color="red",
                    annotation_text="-0.99",
                )

                fig_wave.update_layout(
                    title=f"Waveform: {selected_clip.name}",
                    xaxis_title="Time (seconds)",
                    yaxis_title="Amplitude",
                    yaxis={"range":[-1.05, 1.05]},
                    template="plotly_white",
                )

                st.plotly_chart(fig_wave, use_container_width=True)

            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Could not load audio clip: {exc}")


        else:
            st.info("No supported audio files found in the audio directory.")

    render_spectrogram_inspector(audio_dir_path)

with tab_report:
    card_language = st.text_input("Dataset card language codes", placeholder="e.g. en, ta")
    st.download_button(
        label="Download dataset card",
        data=generate_dataset_card(dataset_name, meta_result, audio_result, license_name, card_language),
        file_name="DATASET_CARD.md",
        mime="text/markdown",
    )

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

    json_report = generate_json_report(
        dataset_name=dataset_name,
        meta=meta_result,
        audio=audio_result,
        license_name=license_name,
    )
    st.download_button(
        label="⬇️ Download JSON Report",
        data=json_report,
        file_name="mdc_audit_report.json",
        mime="application/json",
    )

    csv_report = generate_csv_report(
        dataset_name=dataset_name,
        meta=meta_result,
        audio=audio_result,
        license_name=license_name,
    )
    st.download_button(
        label="⬇️ Download CSV Report",
        data=csv_report,
        file_name="mdc_audit_report.csv",
        mime="text/csv",
    )

    html_report = generate_html_report(
        dataset_name=dataset_name,
        meta=meta_result,
        audio=audio_result,
        license_name=license_name,
    )
    st.download_button(
        label="⬇️ Download HTML Report",
        data=html_report,
        file_name="mdc_audit_report.html",
        mime="text/html",
    )

    if audio_result is not None:
        quarantine_csv = generate_quarantine_csv(
            audio_result,
            silence_warn_ratio=silence_percent / 100.0,
            snr_threshold_db=snr_threshold_db,
        )
        st.download_button(
            label="⬇️ Download Quarantine CSV",
            data=quarantine_csv,
            file_name="mdc_audit_quarantine.csv",
            mime="text/csv",
        )

# --- Side-by-Side Metadata Comparison (Issue #17) ---
def _load_metadata_file(uploaded_file):
    import pandas as pd
    if uploaded_file is None:
        return None
    sep = "\t" if uploaded_file.name.lower().endswith(".tsv") else ","
    return pd.read_csv(uploaded_file, sep=sep)


def _compute_dataset_metrics(df):
    total_clips = len(df)
    speaker_col = next((c for c in ["client_id", "speaker_id", "speaker"] if c in df.columns), None)
    gender_col = next((c for c in ["gender", "sex"] if c in df.columns), None)

    unique_speakers = int(df[speaker_col].nunique(dropna=True)) if speaker_col else 0
    missing_pct = float(df.isna().mean().mean() * 100) if total_clips > 0 else 0.0

    gender_counts = {}
    if gender_col:
        vc = df[gender_col].fillna("missing").astype(str).str.strip().str.lower().value_counts()
        gender_counts = {str(k): int(v) for k, v in vc.items()}

    return {
        "total_clips": total_clips,
        "unique_speakers": unique_speakers,
        "missing_pct": round(missing_pct, 2),
        "gender_counts": gender_counts,
    }


def render_comparison_section():
    import plotly.graph_objects as go
    import streamlit as st

    st.divider()
    st.subheader("Compare Two Datasets (TSV / CSV)")
    col_u1, col_u2 = st.columns(2)
    with col_u1:
        file_a = st.file_uploader("Dataset A (TSV or CSV)", type=["tsv", "csv"], key="cmp_file_a")
    with col_u2:
        file_b = st.file_uploader("Dataset B (TSV or CSV)", type=["tsv", "csv"], key="cmp_file_b")

    if not file_a or not file_b:
        st.info("Upload two metadata TSV/CSV files above to compare them side by side.")
        return

    df_a = _load_metadata_file(file_a)
    df_b = _load_metadata_file(file_b)
    metrics_a = _compute_dataset_metrics(df_a)
    metrics_b = _compute_dataset_metrics(df_b)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**{file_a.name}**")
        st.metric("Total Clips", f"{metrics_a['total_clips']:,}")
        st.metric("Unique Speakers", f"{metrics_a['unique_speakers']:,}")
        st.metric("Missing Metadata", f"{metrics_a['missing_pct']:.2f}%")
    with c2:
        st.markdown(f"**{file_b.name}**")
        st.metric("Total Clips", f"{metrics_b['total_clips']:,}", delta=metrics_b["total_clips"] - metrics_a["total_clips"])
        st.metric("Unique Speakers", f"{metrics_b['unique_speakers']:,}", delta=metrics_b["unique_speakers"] - metrics_a["unique_speakers"])
        st.metric("Missing Metadata", f"{metrics_b['missing_pct']:.2f}%", delta=round(metrics_b["missing_pct"] - metrics_a["missing_pct"], 2), delta_color="inverse")

    fig = go.Figure(data=[
        go.Bar(name=file_a.name, x=["Total Clips", "Unique Speakers"], y=[metrics_a["total_clips"], metrics_a["unique_speakers"]]),
        go.Bar(name=file_b.name, x=["Total Clips", "Unique Speakers"], y=[metrics_b["total_clips"], metrics_b["unique_speakers"]]),
    ])
    fig.update_layout(barmode="group", title="Dataset Size Comparison")
    st.plotly_chart(fig, use_container_width=True)

    all_genders = sorted(set(metrics_a["gender_counts"].keys()) | set(metrics_b["gender_counts"].keys()))
    if all_genders:
        g_fig = go.Figure(data=[
            go.Bar(name=file_a.name, x=all_genders, y=[metrics_a["gender_counts"].get(g, 0) for g in all_genders]),
            go.Bar(name=file_b.name, x=all_genders, y=[metrics_b["gender_counts"].get(g, 0) for g in all_genders]),
        ])
        g_fig.update_layout(barmode="group", title="Gender Ratio / Distribution Comparison")
        st.plotly_chart(g_fig, use_container_width=True)


render_comparison_section()
