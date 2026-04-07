from pathlib import Path

from md_splitter.parser import analyze_markdown


def test_analyze_markdown_collects_document_stats_and_heading_candidates() -> None:
    document, candidates = analyze_markdown(Path("tests/fixtures/sample.md"))

    assert document.char_count == len(document.text)
    assert document.lines == tuple(document.text.splitlines())
    assert any(candidate.break_type == "heading_1" for candidate in candidates)
    assert any(candidate.break_type == "heading_2" for candidate in candidates)
    assert candidates[0].line_number == 1


def test_analyze_markdown_auto_detects_gbk(tmp_path: Path) -> None:
    path = tmp_path / "gbk_sample.md"
    path.write_bytes("## 第二天\n\n前往港区。".encode("gbk"))

    document, candidates = analyze_markdown(path)

    assert document.encoding == "gbk"
    assert any(candidate.break_type == "heading_2" for candidate in candidates)


def test_analyze_markdown_detects_chat_turn_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "chat_sample.md"
    path.write_text(
        "\n".join(
            [
                "---",
                "",
                "**You:**",
                "请开始下一章。",
                "",
                "**Gemini:**",
                "## 第二章",
                "剧情正文。",
            ]
        ),
        encoding="utf-8",
    )

    _, candidates = analyze_markdown(path)

    assert any(candidate.break_type == "user_turn" for candidate in candidates)
    assert any(candidate.break_type == "assistant_turn" for candidate in candidates)
