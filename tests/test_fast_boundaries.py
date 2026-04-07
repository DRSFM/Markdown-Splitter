from pathlib import Path

from md_splitter.models import CandidateBreak, Document
from md_splitter.parser import analyze_markdown
from md_splitter.splitter import RuleSplitter


def test_rule_splitter_prefers_assistant_turn_boundaries_for_chat_exports(tmp_path: Path) -> None:
    path = tmp_path / "chat_export.md"
    path.write_text(
        "\n".join(
            [
                "---",
                "",
                "**You:**",
                "第一轮提问，铺垫剧情开始。" * 10,
                "",
                "**Gemini:**",
                "## 第一章",
                "这是第一章正文。" * 40,
                "",
                "---",
                "",
                "**You:**",
                "第二轮提问，推动剧情转场。" * 10,
                "",
                "**Gemini:**",
                "## 第二章",
                "这是第二章正文。" * 40,
            ]
        ),
        encoding="utf-8",
    )
    document, candidates = analyze_markdown(path)

    chapters = RuleSplitter(min_chars=150, ideal_chars=260, max_chars=320).split(document, candidates)

    assert len(chapters) >= 2
    assert chapters[0].content.lstrip().startswith("---")
    assert chapters[1].content.lstrip().startswith("**Gemini:**")


def test_rule_splitter_can_exceed_soft_max_to_reach_next_safe_boundary() -> None:
    text = (
        "---\n\n"
        "**You:**\n"
        + ("铺垫对话。" * 40)
        + "\n\n**Gemini:**\n## 第一章\n"
        + ("正文A。" * 80)
        + "\n\n---\n\n**You:**\n"
        + ("承接提问。" * 40)
        + "\n\n**Gemini:**\n## 第二章\n"
        + ("正文B。" * 40)
    )
    document = Document(
        path=Path("virtual.md"),
        text=text,
        lines=tuple(text.splitlines()),
        char_count=len(text),
        encoding="utf-8",
    )
    assistant_offset = text.index("**Gemini:**", text.index("## 第二章") - 20)
    candidates = [
        CandidateBreak(1, 0, "separator", 0.8, "start"),
        CandidateBreak(4, text.index("**Gemini:**"), "assistant_turn", 0.95, "assistant turn"),
        CandidateBreak(8, assistant_offset, "assistant_turn", 0.95, "assistant turn 2"),
    ]

    chapters = RuleSplitter(min_chars=150, ideal_chars=220, max_chars=260).split(document, candidates)

    assert len(chapters) == 2
    assert chapters[0].end_offset == assistant_offset
