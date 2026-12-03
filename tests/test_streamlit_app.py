"""Interface tests using Streamlit's built-in test runner."""

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from app.ui_helpers import escape_markdown, safe_pdf_name, save_uploads
from src.config import PROJECT_ROOT

APP = str(PROJECT_ROOT / "app/streamlit_app.py")


@pytest.fixture
def papers(tmp_path, monkeypatch):
    """Point the app at a temporary paper folder."""

    with pymupdf.open() as document:
        document.new_page().insert_text(
            (72, 72), "BM25 is a robust baseline for retrieval."
        )
        document.save(tmp_path / "beir.pdf")

    monkeypatch.setenv("PAPERS_DIR", str(tmp_path))
    return tmp_path


def run_question(offline, text="Which baseline is robust?"):
    app = AppTest.from_file(APP, default_timeout=60).run()
    app.sidebar.selectbox[1].select("Keyword")
    app.sidebar.radio[1].set_value(
        "Offline preview" if offline else "OpenAI"
    )
    app.text_area[0].input(text)
    return app.button[0].click().run()


def test_app_loads():
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert app.title[0].value == "Academic Research Assistant"


def test_offline_question_shows_citations_and_evidence(papers):
    app = run_question(offline=True)

    assert not app.exception
    assert not app.error
    assert [t.label for t in app.tabs] == [
        "Answer & Citations", "Retrieved Passages", "Evidence Check",
    ]
    assert any("beir.pdf" in m.value.replace("\\", "") for m in app.markdown)
    assert app.metric[1].value == "1"


def test_missing_api_key_shows_guidance(papers, monkeypatch):
    # An empty value also prevents a local .env from supplying a key.
    monkeypatch.setenv("OPENAI_API_KEY", "")

    app = run_question(offline=False)

    assert not app.exception
    assert "OPENAI_API_KEY" in app.error[0].value


def test_blank_question_warns(papers):
    app = run_question(offline=True, text="   ")

    assert app.warning[0].value == "Please enter a question."


def test_markdown_is_escaped():
    assert escape_markdown("![x](http://a)").startswith("\\!\\[x\\]")


@pytest.mark.parametrize("name", [
    "../../evil.pdf", "..\\..\\evil.pdf", "[a];b.pdf", "...pdf",
])
def test_unsafe_upload_names_are_cleaned(name):
    cleaned = safe_pdf_name(name)

    assert cleaned.endswith(".pdf")
    assert not set(cleaned) & set("/\\[];")


def test_duplicate_upload_names_are_kept(tmp_path):
    folder = save_uploads([("a.pdf", b"1"), ("a.pdf", b"2")], tmp_path)

    assert len(list(folder.glob("*.pdf"))) == 2
