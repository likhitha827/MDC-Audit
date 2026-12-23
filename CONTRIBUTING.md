# Contributing to `mdc-audit`

Thank you for contributing to **MDC Dataset Quality & Bias Auditor** during **Winter of Code Social (WOCS)**!

## Getting Started
1. **Fork** this repository and clone your fork locally.
2. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate | macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   pip install -e .
   ```
3. Run the test suite to verify everything works:
   ```bash
   pytest
   ```

## Workflow
1. Pick an issue (look for `good first issue` or `WOCS` labels) and comment on it to get assigned.
2. Create a feature branch:
   ```bash
   git checkout -b feat/short-description
   ```
3. Make your changes and add/update tests in `tests/`.
4. Check formatting and tests before pushing:
   ```bash
   ruff check .
   pytest
   ```
5. Open a Pull Request referencing the issue number (e.g., `Closes #12`).

## AI Policy (WOCS)
- **AI-assisted contributions are allowed**, provided you **understand every line you submit**, test your changes locally (`pytest` and `ruff check .`), and avoid blind copy-pasting.
- Unexplained, broken, or low-effort AI-generated PRs will be closed without merging.

## Issue Assignment Guidelines
- **Maximum 2 active issues at a time:** Contributors may hold at most **2 assigned issues** simultaneously and must submit a **separate Pull Request** for each. You can claim a new issue once one of your current PRs is **merged**.
- **24-hour activity policy:** Please open a Pull Request (or share a brief progress update on the issue) within **24 hours** of being assigned. Issues with no activity after 24 hours may be unassigned so other contributors can pick them up.
