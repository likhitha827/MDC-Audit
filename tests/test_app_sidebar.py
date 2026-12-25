from pathlib import Path

from streamlit.testing.v1 import AppTest

from mdc_audit import __version__

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def test_sidebar_shows_version_and_license_reminder():
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception
    captions = [caption.value for caption in at.sidebar.caption]
    assert any(f"v{__version__}" in text for text in captions)
    assert any(
        "license" in text.lower() and "Mozilla Data Collective" in text for text in captions
    )
