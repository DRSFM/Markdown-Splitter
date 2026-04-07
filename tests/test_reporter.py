import json
from pathlib import Path

from md_splitter.parser import analyze_markdown
from md_splitter.reporter import strip_front_matter, write_split_output
from md_splitter.self_check import run_self_check
from md_splitter.splitter import RuleSplitter


def test_write_split_output_creates_expected_files(tmp_path: Path) -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )

    outputs = write_split_output(document, chapters, tmp_path)

    assert len(outputs.chapter_files) == len(chapters)
    assert outputs.index_file.exists()
    assert outputs.report_file.exists()

    metadata = json.loads(outputs.index_file.read_text(encoding="utf-8"))
    assert metadata["source"] == document.path.name
    assert metadata["chapter_count"] == len(chapters)


def test_written_chapter_bodies_reconstruct_original_text(tmp_path: Path) -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )

    outputs = write_split_output(document, chapters, tmp_path)

    rebuilt = "".join(
        strip_front_matter(chapter_file.read_text(encoding="utf-8"))
        for chapter_file in outputs.chapter_files
    )

    assert rebuilt == document.text


def test_split_report_includes_timeline_and_issue_sections(tmp_path: Path) -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )
    issues = run_self_check(chapters, min_chars=60, max_chars=180)

    outputs = write_split_output(document, chapters, tmp_path, issues=issues)
    report_text = outputs.report_file.read_text(encoding="utf-8")

    assert "## Timeline" in report_text
    assert "## Self Check" in report_text


def test_split_report_prefers_llm_chapter_summary_when_present(tmp_path: Path) -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )
    chapters[0] = type(chapters[0])(
        index=chapters[0].index,
        title=chapters[0].title,
        content=chapters[0].content,
        char_count=chapters[0].char_count,
        summary="这是一段更像人工编辑撰写的章节概述。",
        split_reasons=chapters[0].split_reasons,
        start_offset=chapters[0].start_offset,
        end_offset=chapters[0].end_offset,
    )

    outputs = write_split_output(document, chapters, tmp_path, issues=[])
    report_text = outputs.report_file.read_text(encoding="utf-8")

    assert "这是一段更像人工编辑撰写的章节概述。" in report_text


def test_split_report_includes_runtime_metadata(tmp_path: Path) -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))
    chapters = RuleSplitter(min_chars=60, ideal_chars=120, max_chars=180).split(
        document,
        candidates,
    )

    outputs = write_split_output(
        document,
        chapters,
        tmp_path,
        issues=[],
        metadata={
            "encoding": "utf-8",
            "mode": "fast",
            "llm_enabled": False,
            "elapsed_seconds": 1.25,
            "cache_hits": 2,
            "prompt_cache_hits": 1,
            "prefix_cache_hit_chars": 1200,
            "prefix_cache_reused_chapters": 1,
            "auto_fix_applied": False,
            "issues_before_fix": 2,
            "issues_after_fix": 0,
        },
    )
    report_text = outputs.report_file.read_text(encoding="utf-8")

    assert "## Run Metadata" in report_text
    assert "encoding: `utf-8`" in report_text
    assert "issues_before_fix: 2" in report_text
