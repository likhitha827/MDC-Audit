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

### Audit Hugging Face speech metadata

Use `run` with a local UTF-8 `metadata.csv` or a flat `.parquet` file.
For example, save these rows in
`metadata.csv` and place the recordings under `clips/`:

```csv
file_name,text,client_id
intro.wav,Welcome to class,001
unit 1/café lesson.wav,Read the next line,002
```

Run from the dataset directory after the editable installation above.
Supply paths relative to `--audio-dir`, including any subfolders. Omit
`--audio-dir` for a metadata-only audit. Use the command for your format.

```bash
python -m mdc_audit.cli run --metadata metadata.csv --audio-dir clips --output csv-report.json
python -m mdc_audit.cli run --metadata metadata.parquet --audio-dir clips --output parquet-report.json
```

- `file_name` maps to `path`. Use `text` or `transcription` for `sentence`.
  Existing columns take precedence in this order: `path`, `audio_file`, `file_name`
  and `sentence`, `transcription`, `text`. Missing cells in a preferred column
  stay missing. Extra columns are retained.
- In these CSVs, empty fields are missing. Other values retain their spelling,
  including `001`, `NA`, `NULL`, `NaN` and `1.2300`. Quote commas and multiline text.
- Parquet uses nullable types to preserve missing values and integer IDs.
  The quickstart installs `pyarrow>=17.0.0`. If the engine is missing, repeat
  the dependency installation in the environment running the CLI.
- Before the CSV header, empty or whitespace-only lines are ignored, including
  after a UTF-8 BOM. Quoted fields and delimiters count as content. Blank records
  after the header are invalid. Blank lines inside quoted text are preserved.
- Match filenames exactly, including spaces supported by your filesystem.
  Empty or whitespace-only paths are ignored during audio matching.

Supply external audio files. The CLI does not download datasets or extract
embedded audio from bytes or nested structures. This adapter does not extend
`filter` inputs, batch discovery or Streamlit upload formats.

### Export a dataset card

Use `mdc-audit run -m metadata.csv -a clips --format card --language en,ta -o DATASET_CARD.md`
or choose **Download dataset card** in the Streamlit report tab. Supply a verified
license identifier with `--license`. The default is marked unknown. Language codes
are optional, and size categories use metadata rows because audio scans may be capped.

### Filter a training subset

Use `mdc-audit filter` to write a new TSV containing only rows that pass all enabled
checks. The examples use the equivalent Python module command. Run them from a
dataset directory with a UTF-8 `validated.tsv` and a `clips/` folder.

- `--metadata` (`-m`) accepts a UTF-8 TSV or CSV with a header. Use `path` and
  `sentence` (Common Voice) or `audio_file` and `transcription` (Spontaneous Speech).
  Filtering rejects duplicate headers and ambiguous pairs such as both `path` and
  `audio_file`. A transcript is optional for audio-only checks.
- `--audio-dir` (`-a`) is the root for relative recording paths, including subfolders.
  Use the exact filename, including leading spaces. Both slash styles work.
  Empty or whitespace-only references, absolute paths and parent traversal are
  rejected. On Windows, avoid names ending in spaces or dots. The filter rejects
  them to prevent Windows from silently opening a different file.
- `--output` (`-o`) must name a new `.tsv` file. Retained rows keep their original
  columns, field values, order and duplicates, including leading zeros and literal
  strings such as `NA`. Quoting and line endings may change.

Enable **at least one** of these criteria. Numeric bounds are inclusive.

| Option | Keep a recording when |
| --- | --- |
| `--exclude-clipped` | Its peak amplitude after mono downmix and rounding to four decimals is below 0.99. |
| `--max-silence` | The fraction of mono samples with absolute amplitude below 0.01 is at most this ratio (0–1). |
| `--min-snr` | Estimated signal-to-noise ratio meets this minimum in dB. |
| `--min-wps` | The transcript contains at least this many words per second of audio. |
| `--max-wps` | The transcript contains at most this many words per second of audio. |

Use finite thresholds and nonnegative speaking rates. The minimum rate cannot
exceed the maximum. Missing, corrupt or inaccessible recordings are excluded.
A NaN or infinite sample in any channel excludes the recording as
`nonfinite_audio`, regardless of the selected criteria.
An unavailable SNR or speaking rate excludes a row only if that measurement is
required. For example, a blank transcript cannot satisfy a speaking-rate check.

```bash
# Remove clipped recordings and clips with more than 50% silence
python -m mdc_audit.cli filter --metadata validated.tsv --audio-dir clips --exclude-clipped --max-silence 0.5 --output clean.tsv

# Require at least 20 dB SNR and 1–4 words per second
python -m mdc_audit.cli filter --metadata validated.tsv --audio-dir clips --min-snr 20 --min-wps 1 --max-wps 4 --output speech.tsv

# Also write Hugging Face AudioFolder metadata for the retained recordings
python -m mdc_audit.cli filter --metadata validated.tsv --audio-dir clips --exclude-clipped --output filtered.tsv --hf-output metadata.csv
```

The summary counts each excluded row once. Reason counts can overlap when a
clip fails several checks. If no rows qualify, the command warns and writes
headers only.

For [Hugging Face AudioFolder](https://huggingface.co/docs/hub/datasets-audio),
place `metadata.csv` beside or above all retained audio files. The CSV uses
`file_name` paths relative to the CSV directory, maps the required transcript
column to `text` and keeps compatible extra columns. Avoid existing `audio`,
`text`, `file_name` and `*_file_name` columns. The CSV references existing files.
Keep the audio and its directory structure with the metadata. Avoid split-like
filenames such as `training.tsv` beside the CSV, since automatic split discovery
can select those files instead. For exact string values, read the TSV as text
or specify column types when loading the CSV.

**Output safety:** Filtering leaves the input metadata and audio in place.
Choose unused filenames in existing, writable directories on filesystems that
support hard links. If hard links are unavailable, choose a compatible destination
such as a local NTFS volume. Both files are prepared before publication. Each
output is published separately without overwriting existing files.

If the TSV is published and CSV publication fails, the command reports both
paths and exits with a nonzero status. It never automatically deletes a published
destination. Check both paths before retrying, since another process may have
changed them. Cleanup is limited to temporary staging files and directories.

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
