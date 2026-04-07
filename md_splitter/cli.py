"""CLI entrypoints for md_splitter."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import click
from dotenv import load_dotenv

from md_splitter.cache import DocumentSplitCache, FileCache
from md_splitter.config import resolve_split_config
from md_splitter.llm_adapter import LiteLLMAdapter, get_litellm_completion, load_llm_config
from md_splitter.parser import analyze_markdown
from md_splitter.reporter import write_split_output
from md_splitter.self_check import apply_auto_fixes, run_self_check
from md_splitter.splitter import FastLLMSplitter, LLMSplitter, RuleSplitter

ENCODING_CHOICES = click.Choice(["auto", "utf-8", "utf-8-sig", "gbk"], case_sensitive=False)


@click.group()
def main() -> None:
    """Markdown splitting utilities."""


@main.command()
@click.option("--port", default=8765, show_default=True, type=int, help="Port for the web server.")
@click.option("--no-browser", is_flag=True, help="Do not auto-open the browser.")
def serve(port: int, no_browser: bool) -> None:
    """Start a local web UI for drag-and-split workflow."""
    try:
        import uvicorn
    except ImportError:
        raise click.UsageError(
            "Web dependencies not installed. Run: pip install md-splitter[web]"
        )

    if not no_browser:
        import threading
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=[f"http://localhost:{port}"]).start()

    click.echo(f"Starting MD Splitter web UI at http://localhost:{port}")
    uvicorn.run("md_splitter.server:app", host="127.0.0.1", port=port, log_level="warning")


@main.command()
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--min-chars", default=6000, show_default=True, type=int)
@click.option("--max-chars", default=15000, show_default=True, type=int)
@click.option("--ideal-chars", default=9000, show_default=True, type=int)
@click.option("--encoding", type=ENCODING_CHOICES, default="auto", show_default=True)
def analyze(file: Path, min_chars: int, max_chars: int, ideal_chars: int, encoding: str) -> None:
    """Inspect a Markdown file and print basic parser results."""
    document, candidates = analyze_markdown(file, encoding=encoding)

    click.echo("Document statistics:")
    click.echo(f"  file: {document.path}")
    click.echo(f"  lines: {len(document.lines)}")
    click.echo(f"  characters: {document.char_count}")
    click.echo(f"  encoding: {document.encoding}")
    click.echo(
        "  requested char window: "
        f"min={min_chars}, ideal={ideal_chars}, max={max_chars}"
    )
    click.echo("Candidate breaks:")

    if not candidates:
        click.echo("  (none)")
        return

    for candidate in candidates:
        click.echo(
            "  "
            f"- line {candidate.line_number}, offset {candidate.char_offset}, "
            f"type={candidate.break_type}, confidence={candidate.confidence:.2f}, "
            f"reason={candidate.reason}"
        )


@main.command()
@click.argument("file", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("-o", "--output-dir", type=click.Path(file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Print the split plan without writing files.")
@click.option("--min-chars", type=int)
@click.option("--max-chars", type=int)
@click.option("--ideal-chars", type=int)
@click.option("--encoding", type=ENCODING_CHOICES)
@click.option("--model", type=str, help="LLM model name. Can also come from .env.")
@click.option("--api-key", type=str, help="LLM API key. Prefer storing this in .env.")
@click.option(
    "--api-base-url",
    type=str,
    help="LLM API base URL. Prefer storing this in .env.",
)
@click.option("--no-llm", is_flag=True, help="Force rule-based splitting only.")
@click.option(
    "--mode",
    type=click.Choice(["fast", "balanced", "deep"], case_sensitive=False),
    help="Split strategy. fast=pure rules, balanced=light LLM, deep=full LLM outline + summaries.",
)
@click.option("--summary-only", is_flag=True, help="Only print the LLM-generated outline.")
@click.option(
    "--summary-chunk-chars",
    default=4000,
    show_default=True,
    type=int,
    help="Chunk size used for map-stage LLM summarization.",
)
@click.option(
    "--window-chars",
    default=5000,
    show_default=True,
    type=int,
    help="Window size used for candidate break scoring.",
)
@click.option(
    "--overlap-chars",
    default=500,
    show_default=True,
    type=int,
    help="Overlap between adjacent LLM scoring windows.",
)
@click.option("--llm-timeout", type=float, help="Per-request timeout in seconds for LLM calls.")
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Directory used to cache LLM responses.",
)
@click.option("--self-check/--no-self-check", default=True, show_default=True)
@click.option("--auto-fix", is_flag=True, help="Apply conservative boundary-only fixes after self-check.")
@click.option("--verbose", is_flag=True, help="Show stage-level progress output.")
@click.option("--debug", is_flag=True, help="Show verbose output plus cache and timing details.")
def split(
    file: Path,
    output_dir: Path | None,
    dry_run: bool,
    min_chars: int | None,
    max_chars: int | None,
    ideal_chars: int | None,
    encoding: str | None,
    model: str | None,
    api_key: str | None,
    api_base_url: str | None,
    no_llm: bool,
    mode: str | None,
    summary_only: bool,
    summary_chunk_chars: int,
    window_chars: int,
    overlap_chars: int,
    llm_timeout: float | None,
    cache_dir: Path | None,
    self_check: bool,
    auto_fix: bool,
    verbose: bool,
    debug: bool,
) -> None:
    """Create a split plan from parser candidates."""
    start_time = time.monotonic()
    log_debug = debug
    log_verbose = verbose or debug

    resolved = resolve_split_config(
        {
            "mode": mode,
            "min_chars": min_chars,
            "ideal_chars": ideal_chars,
            "max_chars": max_chars,
            "encoding": encoding,
            "cache_dir": cache_dir,
            "llm_timeout": llm_timeout,
        }
    )
    cache_dir = resolved.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)

    _progress("parsing input markdown", log_verbose)
    document, candidates = analyze_markdown(file, encoding=resolved.encoding)
    _debug(f"resolved encoding={document.encoding}, candidates={len(candidates)}", log_debug)

    _progress("building splitter", log_verbose)
    splitter = _build_splitter(
        min_chars=resolved.min_chars,
        ideal_chars=resolved.ideal_chars,
        max_chars=resolved.max_chars,
        model=model,
        api_key=api_key,
        api_base_url=api_base_url,
        no_llm=no_llm,
        mode=resolved.mode,
        summary_chunk_chars=summary_chunk_chars,
        window_chars=window_chars,
        overlap_chars=overlap_chars,
        llm_timeout=resolved.llm_timeout,
        cache_dir=cache_dir,
    )

    if summary_only:
        if not isinstance(splitter, LLMSplitter) or splitter.adapter is None:
            raise click.UsageError(
                "LLM summary requires balanced/deep mode plus configured model credentials. Put them in .env or pass them by CLI."
            )
        _progress("generating global outline", log_verbose)
        outline = splitter.generate_outline(document)
        click.echo("Global outline:")
        click.echo(outline or "(empty)")
        return

    prefix_cache = DocumentSplitCache(cache_dir)
    prefix_hit = prefix_cache.find_longest_prefix_hit(document.text)
    reused_chapters = []
    split_start = 0
    split_index = 1
    if prefix_hit is not None:
        _progress("prefix cache hit detected", log_verbose)
        reused_chapters = _restore_reused_chapters(document.text, prefix_hit["chapters"])
        split_start = len(prefix_hit["text"])
        split_index = len(reused_chapters) + 1
        _debug(
            f"reused chapters={len(reused_chapters)}, prefix chars={prefix_cache.last_prefix_hit_chars}, split_start={split_start}",
            log_debug,
        )

    _progress("splitting chapters", log_verbose)
    new_chapters = splitter.split(
        document,
        candidates,
        start_offset=split_start,
        start_index=split_index,
    )
    chapters = reused_chapters + new_chapters

    issues_before_fix = 0
    issues_after_fix = 0
    fix_notes: list[str] = []
    issues = []

    if self_check:
        _progress("running self-check", log_verbose)
        issues = run_self_check(chapters, min_chars=resolved.min_chars, max_chars=resolved.max_chars)
        issues_before_fix = len(issues)
        issues_after_fix = issues_before_fix
        _debug(f"self-check issues before fix={issues_before_fix}", log_debug)
        if auto_fix and issues:
            _progress("applying auto-fix", log_verbose)
            chapters, fix_notes = apply_auto_fixes(
                document,
                chapters,
                candidates,
                issues,
                min_chars=resolved.min_chars,
                ideal_chars=resolved.ideal_chars,
                max_chars=resolved.max_chars,
            )
            issues = run_self_check(chapters, min_chars=resolved.min_chars, max_chars=resolved.max_chars)
            issues_after_fix = len(issues)
            _debug(f"auto-fix notes={len(fix_notes)}, issues after fix={issues_after_fix}", log_debug)

    click.echo("Split plan:")
    click.echo(f"  file: {document.path}")
    click.echo(f"  chapters: {len(chapters)}")
    click.echo(f"  mode: {_mode_label(splitter)}")
    if prefix_hit is not None and reused_chapters:
        click.echo(f"  prefix_cache_hit: reused {len(reused_chapters)} chapter(s)")

    for chapter in chapters:
        click.echo(
            "  "
            f"- Chapter {chapter.index}: title={chapter.title}, chars={chapter.char_count}, "
            f"start={chapter.start_offset}, end={chapter.end_offset}, "
            f"reasons={', '.join(chapter.split_reasons)}"
        )

    if dry_run:
        click.echo("Dry run only; no files were written.")
        return

    if output_dir is None:
        raise click.UsageError("Output directory is required unless --dry-run is used.")

    metadata = {
        "encoding": document.encoding,
        "mode": resolved.mode,
        "llm_enabled": isinstance(splitter, LLMSplitter) and splitter.adapter is not None,
        "elapsed_seconds": round(time.monotonic() - start_time, 2),
        "cache_hits": getattr(getattr(splitter, "cache", None), "hits", 0),
        "prompt_cache_hits": getattr(splitter, "stats", {}).get("prompt_cache_hits", 0) if isinstance(splitter, LLMSplitter) else 0,
        "prefix_cache_hit_chars": prefix_cache.last_prefix_hit_chars,
        "prefix_cache_reused_chapters": prefix_cache.last_reused_chapters,
        "auto_fix_applied": auto_fix and bool(fix_notes),
        "issues_before_fix": issues_before_fix if self_check else None,
        "issues_after_fix": issues_after_fix if self_check else None,
        "llm_requests": getattr(splitter, "stats", {}).get("llm_requests", 0) if isinstance(splitter, LLMSplitter) else 0,
        "prompt_tokens": getattr(splitter, "stats", {}).get("prompt_tokens", 0) if isinstance(splitter, LLMSplitter) else 0,
        "completion_tokens": getattr(splitter, "stats", {}).get("completion_tokens", 0) if isinstance(splitter, LLMSplitter) else 0,
        "response_cost": round(float(getattr(splitter, "stats", {}).get("response_cost", 0.0)), 6) if isinstance(splitter, LLMSplitter) else None,
        "fix_notes_count": len(fix_notes),
    }

    _progress("writing output files", log_verbose)
    outputs = write_split_output(
        document,
        chapters,
        output_dir,
        issues=issues if self_check else [],
        metadata=metadata,
    )
    prefix_cache.save_snapshot(document.text, chapters)

    click.echo(f"Wrote split output to: {output_dir}")
    click.echo(f"  index: {outputs.index_file.name}")
    click.echo(f"  report: {outputs.report_file.name}")
    if self_check:
        click.echo(f"  self_check_issues: {len(issues)}")


def _build_splitter(
    *,
    min_chars: int,
    ideal_chars: int,
    max_chars: int,
    model: str | None,
    api_key: str | None,
    api_base_url: str | None,
    no_llm: bool,
    mode: str,
    summary_chunk_chars: int,
    window_chars: int,
    overlap_chars: int,
    llm_timeout: float,
    cache_dir: Path,
) -> RuleSplitter:
    if os.getenv("MD_SPLITTER_DISABLE_DOTENV") != "1":
        load_dotenv()

    if no_llm:
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    if mode.lower() == "fast":
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    resolved_model = model or os.getenv("MD_SPLITTER_MODEL")
    if resolved_model is None:
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    config = load_llm_config(
        model=resolved_model,
        api_key=api_key,
        api_base=api_base_url,
        timeout=llm_timeout,
    )
    if not config.api_key:
        click.echo(
            "Warning: no API key configured; falling back to rule-based mode.",
            err=True,
        )
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )
    try:
        get_litellm_completion()
    except RuntimeError:
        click.echo(
            "Warning: LiteLLM is not installed; falling back to rule-based mode.",
            err=True,
        )
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    splitter_cls = FastLLMSplitter if mode.lower() == "balanced" else LLMSplitter
    return splitter_cls(
        min_chars=min_chars,
        ideal_chars=ideal_chars,
        max_chars=max_chars,
        adapter=LiteLLMAdapter(config),
        summary_chunk_chars=summary_chunk_chars,
        window_chars=window_chars,
        overlap_chars=overlap_chars,
        cache=FileCache(cache_dir),
    )


def _restore_reused_chapters(document_text: str, chapter_payloads: list[dict[str, Any]]) -> list:
    restored = []
    from md_splitter.models import Chapter

    for payload in chapter_payloads:
        start_offset = int(payload["start_offset"])
        end_offset = int(payload["end_offset"])
        restored.append(
            Chapter(
                index=int(payload["index"]),
                title=str(payload["title"]),
                content=document_text[start_offset:end_offset],
                char_count=int(payload["char_count"]),
                summary=payload.get("summary"),
                split_reasons=tuple(payload.get("split_reasons", [])),
                start_offset=start_offset,
                end_offset=end_offset,
            )
        )
    return restored


def _progress(message: str, enabled: bool) -> None:
    if enabled:
        click.echo(f"[progress] {message}")


def _debug(message: str, enabled: bool) -> None:
    if enabled:
        click.echo(f"[debug] {message}")


def _mode_label(splitter: RuleSplitter) -> str:
    if isinstance(splitter, FastLLMSplitter):
        return "balanced-llm"
    if isinstance(splitter, LLMSplitter):
        return "deep-llm"
    return "rule-based"
