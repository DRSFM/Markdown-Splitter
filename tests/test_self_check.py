from pathlib import Path

from md_splitter.models import Chapter, SplitIssue
from md_splitter.parser import analyze_markdown
from md_splitter.self_check import (
    apply_auto_fixes,
    build_timeline_summary,
    run_self_check,
)
from md_splitter.splitter import RuleSplitter


def test_run_self_check_flags_short_and_long_chapters() -> None:
    chapters = [
        Chapter(
            index=1,
            title="Short",
            content="abc",
            char_count=3,
            summary=None,
            split_reasons=("reason",),
            start_offset=0,
            end_offset=3,
        ),
        Chapter(
            index=2,
            title="Long",
            content="x" * 300,
            char_count=300,
            summary=None,
            split_reasons=("reason",),
            start_offset=3,
            end_offset=303,
        ),
    ]

    issues = run_self_check(chapters, min_chars=50, max_chars=200)

    assert any(issue.issue_type == "too_short" for issue in issues)
    assert any(issue.issue_type == "too_long" for issue in issues)


def test_build_timeline_summary_returns_medium_length_summary() -> None:
    chapter = Chapter(
        index=1,
        title="Test",
        content=(
            "第一幕里，指挥官与贝尔法斯特在医疗室展开危险而持续的治疗仪式。"
            "随后光辉与贾维斯接连受到波及，局势从个人治疗迅速转向多人失衡，"
            "并为后续武藏的介入与科研区事件埋下明显伏笔。"
        ),
        char_count=88,
        summary=None,
        split_reasons=("reason",),
        start_offset=0,
        end_offset=88,
    )

    summary = build_timeline_summary(chapter)

    assert 50 <= len(summary) <= 150
    assert "医疗室" in summary


def test_run_self_check_flags_dialogue_cut_risk_between_adjacent_chapters() -> None:
    chapters = [
        Chapter(
            index=1,
            title="One",
            content="“别走，”她说，声音停在这里",
            char_count=14,
            summary=None,
            split_reasons=("reason",),
            start_offset=0,
            end_offset=14,
        ),
        Chapter(
            index=2,
            title="Two",
            content="“我还没有说完。”\n接着场景继续。",
            char_count=18,
            summary=None,
            split_reasons=("reason",),
            start_offset=14,
            end_offset=32,
        ),
    ]

    issues = run_self_check(chapters, min_chars=5, max_chars=200)

    assert any(issue.issue_type == "dialogue_boundary_risk" for issue in issues)


def test_run_self_check_flags_title_mismatch_and_continuity_risk() -> None:
    chapters = [
        Chapter(
            index=1,
            title="Chapter 1",
            content="## 真正标题\n普通正文还没结束",
            char_count=14,
            summary=None,
            split_reasons=("reason",),
            start_offset=0,
            end_offset=14,
        ),
        Chapter(
            index=2,
            title="Another",
            content="继续下一段内容。",
            char_count=8,
            summary=None,
            split_reasons=("reason",),
            start_offset=14,
            end_offset=22,
        ),
    ]

    issues = run_self_check(chapters, min_chars=1, max_chars=100)

    assert any(issue.issue_type == "title_mismatch" for issue in issues)
    assert any(issue.issue_type == "continuity_boundary_risk" for issue in issues)


def test_apply_auto_fixes_reduces_short_chapter_count() -> None:
    from md_splitter.models import CandidateBreak, Document

    text = "## One\n\n短章。\n\n## Two\n\n这是一个明显更长的章节内容，用来验证自动合并短章逻辑。"
    doc = Document(
        path=Path("virtual.md"),
        text=text,
        lines=tuple(text.splitlines()),
        char_count=len(text),
        encoding="utf-8",
    )
    chapters = [
        Chapter(
            index=1,
            title="One",
            content=text[:12],
            char_count=len(text[:12]),
            summary=None,
            split_reasons=("reason",),
            start_offset=0,
            end_offset=12,
        ),
        Chapter(
            index=2,
            title="Two",
            content=text[12:],
            char_count=len(text[12:]),
            summary=None,
            split_reasons=("reason",),
            start_offset=12,
            end_offset=len(text),
        ),
    ]
    candidates = [
        CandidateBreak(1, 0, "heading_2", 0.9, "start"),
        CandidateBreak(5, 12, "heading_2", 0.9, "merge point"),
    ]
    issues = run_self_check(chapters, min_chars=20, max_chars=120)

    fixed_chapters, fix_notes = apply_auto_fixes(
        doc,
        chapters,
        candidates,
        issues,
        min_chars=20,
        ideal_chars=80,
        max_chars=120,
    )

    refixed_issues = run_self_check(fixed_chapters, min_chars=20, max_chars=120)

    assert fix_notes
    assert len([issue for issue in refixed_issues if issue.issue_type == "too_short"]) < len(
        [issue for issue in issues if issue.issue_type == "too_short"]
    )
    assert "".join(chapter.content for chapter in fixed_chapters) == doc.text
