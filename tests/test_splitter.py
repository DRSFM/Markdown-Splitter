from pathlib import Path

from md_splitter.parser import analyze_markdown
from md_splitter.splitter import RuleSplitter


def test_rule_splitter_preserves_original_text_when_chapters_are_joined() -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))

    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )

    assert len(chapters) >= 2
    assert chapters[0].start_offset == 0
    assert chapters[-1].end_offset == len(document.text)
    assert "".join(chapter.content for chapter in chapters) == document.text


def test_rule_splitter_prefers_heading_boundaries_for_split_points() -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))

    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )

    assert any("heading_2" in reason for chapter in chapters for reason in chapter.split_reasons)
