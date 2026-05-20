from __future__ import annotations

from pathlib import Path

from app.ingestion.html_parser import parse_html_document


def test_html_cleanup_removes_script_and_style_and_keeps_entities() -> None:
    html = """
    <html>
      <head>
        <title>Demo On&#45;Call &amp; Ops</title>
        <style>.x { color: red; } replication should not appear</style>
        <script>const secret = "replication";</script>
      </head>
      <body>
        <main>
          <h1>Demo On&#45;Call &amp; Ops</h1>
          <h2>Section</h2>
          <p>A &amp; B &#124; C &#12289; D &#65306; done</p>
        </main>
      </body>
    </html>
    """
    doc = parse_html_document("demo-001", html)
    assert "replication" not in doc.clean_text.lower()
    assert "On-Call" in doc.title
    assert "&" in doc.clean_text
    assert "|" in doc.clean_text
    assert "、" in doc.clean_text
    assert "：" in doc.clean_text


def test_malformed_html_still_extracts_h1_h2_h3() -> None:
    raw = Path("data/sop-004.html").read_text(encoding="utf-8")
    doc = parse_html_document("sop-004", raw, fname="sop-004.html")
    assert "On-Call" in doc.title
    assert any(chunk.h2 for chunk in doc.chunks)
    assert any(chunk.h3 for chunk in doc.chunks)
    assert "malformed_html_possible" in doc.warnings


def test_deep_article_structure_without_main_is_parsed() -> None:
    raw = Path("data/sop-005.html").read_text(encoding="utf-8")
    doc = parse_html_document("sop-005", raw, fname="sop-005.html")
    assert len(doc.chunks) > 0
    assert "On-Call" in doc.title
    assert "missing_main_fallback_used" in doc.warnings
    assert len(doc.clean_text) > 100

