"""Prompt builders for the LLM-enhanced split pipeline."""

from __future__ import annotations

from md_splitter.models import CandidateBreak


def build_global_summary_prompt(text_chunk: str) -> str:
    """Build the prompt used for map-stage plot summarization."""
    return (
        "你是一个跑团记录分析专家。以下是一段跑团记录的片段。\n"
        "请提取关键信息：主要事件、涉及角色、地点变化、时间线。\n"
        "输出格式为结构化摘要，每个事件一行。\n"
        "不要改写原文，只做提取和概括。\n\n"
        "[文本片段]\n"
        f"{text_chunk}"
    )


def build_outline_reduce_prompt(chunk_summaries: list[str]) -> str:
    """Build the prompt used to merge map-stage chunk summaries."""
    summaries_text = "\n\n".join(
        f"分块摘要 {index}:\n{summary}"
        for index, summary in enumerate(chunk_summaries, start=1)
    )
    return (
        "你是一个跑团记录总览整理助手。\n"
        "以下是同一篇跑团记录不同片段的结构化摘要。\n"
        "请将它们合并成一份全局剧情大纲，保留事件顺序、角色、地点与时间推进。\n"
        "每个关键事件一行，不要虚构原文没有的信息。\n\n"
        f"{summaries_text}"
    )


def build_break_scoring_prompt(
    outline: str,
    window_text: str,
    candidates: list[CandidateBreak],
    start_line: int,
    end_line: int,
) -> str:
    """Build the prompt used to score candidate split points."""
    candidate_lines = "\n".join(
        f"- line={candidate.line_number}, offset={candidate.char_offset}, "
        f"type={candidate.break_type}, confidence={candidate.confidence:.2f}, "
        f"reason={candidate.reason}"
        for candidate in candidates
    ) or "- (none)"

    return (
        "你是一个跑团记录编辑专家。以下是一段跑团记录，我需要在其中找到合适的章节切分点。\n\n"
        f"全文大纲：\n{outline}\n\n"
        f"当前段落（第{start_line}行到第{end_line}行）：\n{window_text}\n\n"
        f"候选切分点：\n{candidate_lines}\n\n"
        "请对每个候选切分点评分（0-10），并说明理由。\n"
        "评分标准：\n"
        "- 剧情完整性：是否在一个完整事件/场景结束后切分\n"
        "- 上下文独立性：切分后每段是否能独立理解\n"
        "- 避免切断：不在对话、战斗、检定过程中间切\n\n"
        "也可以提出新的切分点建议。\n"
        "输出 JSON 格式。"
    )


def build_chapter_summary_prompt(title: str, outline: str, chapter_text: str) -> str:
    """Build a prompt for a human-like 50-150 char chapter timeline summary."""
    return (
        "你是一个跑团记录编辑助手。请根据以下章节内容，写一段适合放进切分报告的章节时间线摘要。\n"
        "要求：\n"
        "- 使用中文\n"
        "- 50 到 150 字\n"
        "- 像人类编辑写的摘要，不要直接抄原文句子\n"
        "- 重点概括本章发生了什么、局势如何推进、有哪些关键角色或转折\n"
        "- 不要使用项目符号，不要输出标题，只输出一段正文\n\n"
        f"全文大纲：\n{outline or '（无）'}\n\n"
        f"章节标题：\n{title}\n\n"
        f"章节正文：\n{chapter_text}"
    )
