# 🎙️ MDC Dataset Quality & Bias Auditor (`mdc-audit`)

A fast, deterministic (**No AI**) **CLI & Streamlit dashboard** for auditing **Mozilla Data Collective (MDC)** open speech and language datasets before you train or publish models.

Built for **Winter of Code Social (WOCS)** — designed to be modular, beginner-friendly, and easy for contributors to extend.

**🌐 Live Demo:** https://mdc-audit.streamlit.app

---

## ✨ Features

- **Demographic Balance Audit:** Checks gender, age, accent distributions, unique speaker counts, and missing metadata ratios.
- **Audio Health Check:** Scans `.wav`, `.flac`, `.ogg`, and `.mp3` clips for duration, sample-rate consistency, amplitude clipping, dead-air/silence ratio, and estimated per-clip SNR (with a configurable noisy-clip threshold).
- **Instant Demo Mode:** Includes a built-in synthetic MDC dataset generator so you can test the dashboard and CLI without downloading gigabytes first.
- **Markdown Report Export:** Generates a clean dataset audit card ready for GitHub READMEs or model cards.

---

## 📸 Dashboard Screenshots

Explore the three main sections of the MDC-Audit Streamlit dashboard.

### 1. Demographic Balance

Visualizes the dataset's gender, age, and accent distributions, alongside a metadata preview.

<img width="1600" height="765" alt="demographic balance tab" src="https://github.com/user-attachments/assets/9ccf56a3-1b23-445b-b4b3-0da046682480" />


### 2. Audio Health

Displays audio clip duration and silence-ratio distributions, followed by per-clip audio metrics.

The **Preview Flagged WAV Clips** selector lets you play an audited `.wav` flagged for clipping or excessive silence directly in the Audio Health tab. Only the selected file is loaded for playback (maximum 20 MB); missing or unreadable files produce a warning. Clips with ambiguous duplicate filenames are excluded so the wrong recording is never played. This works with a local or mounted audio folder, including the built-in sample data; metadata-only uploads do not provide local audio files.

Also includes a **Spectrogram & Frequency-Cutoff Inspector**: pick a scanned clip (or upload a single clip) to view an interactive log-magnitude STFT spectrogram, the estimated high-frequency cutoff, and a warning when energy rolls off well below the Nyquist frequency (for example 8 kHz audio upsampled to 48 kHz). An optional scan lists the cutoff estimate for every listed clip.

<img width="1600" height="765" alt="audiohealth" src="https://github.com/user-attachments/assets/823a24b4-a405-4e2c-a0cb-4d39e5e91615" />


### 3. Markdown Report

Shows the generated dataset audit report, including dataset details and demographic statistics. The report can also be downloaded as Markdown.

<img width="1600" height="767" alt="markdown report" src="https://github.com/user-attachments/assets/dfe59925-a354-45df-b771-8c43cc7abcd3" />

---

## 🚀 3-Step Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/&lt;your-username&gt;/mdc-audit.git
cd mdc-audit
python -m venv .venv

# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Launch the Web Dashboard

```bash
streamlit run app.py
```

Click **"Load Built-in Sample Dataset"** in the sidebar to see the full audit immediately.

### 3. Or Use the CLI

```bash
# Run on built-in synthetic demo data
mdc-audit demo

# Run on your own Mozilla Data Collective download
mdc-audit run --metadata path/to/validated.tsv --audio-dir path/to/clips --output audit_report.md
```

To print the installed version or check the required Python imports:

```bash
mdc-audit --version
mdc-audit doctor
```

`doctor` reports every import and returns a nonzero exit code if any dependency fails to load.

## Run with Docker

From the repository root, build the image:

```bash
docker build -t mdc-audit .
```

Start the dashboard and open http://localhost:8501. The port is bound to the host loopback interface, so the dashboard is not exposed on your local network.

```bash
docker run --rm -p 127.0.0.1:8501:8501 mdc-audit
```

Use the same image to run the CLI. The demo generates synthetic data inside the temporary container.

```bash
docker run --rm mdc-audit mdc-audit demo
```

For a local dataset, mount its directory read-only. This example assumes it contains `validated.tsv` and a `clips` directory; replace `/absolute/path/to/dataset` with the full host path. The shell writes the report to the host, so the container does not need write access to the dataset.

```bash
docker run --rm -v "/absolute/path/to/dataset:/data:ro" mdc-audit mdc-audit run --metadata /data/validated.tsv --audio-dir /data/clips > audit_report.md
```

To use that dataset in the dashboard, add the same mount to the dashboard command, then enter the paths under `/data` in its sidebar.


### Supported metadata schemas

`mdc-audit` accepts both Mozilla Data Collective metadata layouts:

- **Common Voice / `validated.tsv`**: `path` and `sentence` are read directly.
- **Spontaneous Speech (`ss-corpus-{locale}.tsv`)**: the adapter maps `audio_file` to `path` and `transcription` to `sentence`. Other documented fields (`client_id`, `audio_id`, `duration_ms`, `prompt_id`, `prompt`, `votes`, `age`, `gender`, `accents`, `variant`, `language`, `prompt_upvotes`, `prompt_reports`, `is_edited`, `split`, `char_per_sec`, `quality_tags`) are preserved for downstream use.

When a file contains both layouts, the canonical `path` and `sentence` columns take precedence. Missing optional fields are left absent, and malformed cell values do not stop an audit. `load_metadata_tsv`, `audit_metadata`, and `audit_audio_directory` all normalize supported schemas.

---

## 📜 Dataset Licensing Note

Mozilla Data Collective hosts datasets under **various licenses** (e.g., CC0, CC-BY, custom community licenses). Always verify the specific dataset's license on [Mozilla Data Collective](https://mozilladatacollective.com) before redistributing data or publishing derivatives.

---

## 🤝 Contributing (WOCS)

We welcome first-time and experienced contributors! Read [CONTRIBUTING.md](CONTRIBUTING.md) and check our open issues labeled `good first issue`.

## 📄 License

This project's source code is licensed under the **MIT License** — see [LICENSE](LICENSE).

---

## 👥 Contributors

Thanks to everyone who has contributed to **MDC-Audit**!

<a href="https://github.com/likhitha827/MDC-Audit/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=likhitha827/MDC-Audit" alt="Contributors" />
</a>

If **MDC-Audit** helped you, feel free to star the repository! Stars are optional and never affect issue assignment or PR reviews.
