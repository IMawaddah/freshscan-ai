"""Start the Streamlit app headless and check that the first screen renders without errors."""
from streamlit.testing.v1 import AppTest


def test_app_starts():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception
    assert any("فحص النضارة" in m.value for m in at.markdown)
