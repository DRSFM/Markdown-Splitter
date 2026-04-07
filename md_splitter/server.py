"""Lightweight local web server for drag-and-split workflow."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from md_splitter.cache import FileCache
from md_splitter.llm_adapter import LiteLLMAdapter, get_litellm_completion, load_llm_config
from md_splitter.parser import analyze_markdown
from md_splitter.reporter import write_split_output
from md_splitter.splitter import FastLLMSplitter, LLMSplitter, RuleSplitter

app = FastAPI(title="MD Splitter", docs_url=None, redoc_url=None)

_WEB_DIR = Path(__file__).parent / "web"
_PROJECT_DIR = Path(__file__).parent.parent.resolve()
_USER_DOCS_DIR = _PROJECT_DIR / "user_documents"
_CACHE_DIR = _PROJECT_DIR / ".md_splitter_cache"


class SplitRequest(BaseModel):
    file_path: str
    mode: str = "fast"
    min_chars: int = 6000
    ideal_chars: int = 9000
    max_chars: int = 15000


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = _WEB_DIR / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/defaults")
async def defaults():
    """Return useful default paths for the frontend."""
    return {
        "user_documents": str(_USER_DOCS_DIR),
        "home": str(Path.home()),
    }


@app.post("/api/split")
async def split_file(req: SplitRequest):
    file_path = Path(req.file_path).resolve()

    if not file_path.exists():
        raise HTTPException(status_code=400, detail=f"File not found: {file_path}")
    if not file_path.is_file():
        raise HTTPException(status_code=400, detail=f"Not a file: {file_path}")
    if file_path.suffix.lower() not in (".md", ".markdown", ".txt"):
        raise HTTPException(
            status_code=400,
            detail="Only .md / .markdown / .txt files are supported.",
        )

    # Try writing next to the original file; fall back to user_documents
    output_dir = file_path.parent / f"{file_path.stem}_分解"
    fallback_used = False
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except PermissionError:
        fallback_used = True
        output_dir = _USER_DOCS_DIR / f"{file_path.stem}_分解"
        output_dir.mkdir(parents=True, exist_ok=True)

    try:
        document, candidates = analyze_markdown(file_path, encoding="auto")
        splitter = _build_splitter(
            mode=req.mode,
            min_chars=req.min_chars,
            ideal_chars=req.ideal_chars,
            max_chars=req.max_chars,
        )
        chapters = splitter.split(document, candidates)

        outputs = write_split_output(
            document,
            chapters,
            output_dir,
            clean_output=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Split failed: {exc}") from exc

    return {
        "success": True,
        "source": file_path.name,
        "output_dir": str(output_dir),
        "fallback_used": fallback_used,
        "mode_requested": req.mode,
        "mode_used": _mode_label(splitter),
        "chapter_count": len(chapters),
        "chapters": [
            {
                "index": ch.index,
                "title": ch.title,
                "char_count": ch.char_count,
                "file": outputs.chapter_files[ch.index - 1].name,
            }
            for ch in chapters
        ],
    }


@app.post("/api/split-upload")
async def split_upload(
    file: UploadFile = File(...),
    mode: str = "fast",
    min_chars: int = 6000,
    ideal_chars: int = 9000,
    max_chars: int = 15000,
):
    """Accept a dragged file's content, save to user_documents, then split."""
    filename = file.filename or "uploaded.md"
    if not filename.lower().endswith((".md", ".markdown", ".txt")):
        raise HTTPException(
            status_code=400,
            detail="Only .md / .markdown / .txt files are supported.",
        )

    _USER_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = _USER_DOCS_DIR / filename
    content = await file.read()
    saved_path.write_bytes(content)

    output_dir = _USER_DOCS_DIR / f"{saved_path.stem}_分解"

    try:
        document, candidates = analyze_markdown(saved_path, encoding="auto")
        splitter = _build_splitter(
            mode=mode,
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )
        chapters = splitter.split(document, candidates)
        outputs = write_split_output(
            document,
            chapters,
            output_dir,
            clean_output=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Split failed: {exc}") from exc

    return {
        "success": True,
        "source": filename,
        "output_dir": str(output_dir),
        "fallback_used": False,
        "mode_requested": mode,
        "mode_used": _mode_label(splitter),
        "chapter_count": len(chapters),
        "chapters": [
            {
                "index": ch.index,
                "title": ch.title,
                "char_count": ch.char_count,
                "file": outputs.chapter_files[ch.index - 1].name,
            }
            for ch in chapters
        ],
    }


@app.get("/api/browse")
async def browse_dir(dir: str = ""):
    """List .md files and subdirectories for a given path."""
    if not dir:
        # Default: show user_documents dir and quick-access links
        if os.name == "nt":
            import string

            drives = [
                f"{d}:\\" for d in string.ascii_uppercase if Path(f"{d}:\\").exists()
            ]
        else:
            drives = []

        quick_links = []
        if _USER_DOCS_DIR.is_dir():
            quick_links.append(str(_USER_DOCS_DIR))
        home = Path.home()
        if home.is_dir():
            quick_links.append(str(home))
        desktop = home / "Desktop"
        if desktop.is_dir():
            quick_links.append(str(desktop))
        documents = home / "Documents"
        if documents.is_dir():
            quick_links.append(str(documents))

        return {
            "path": "",
            "parent": None,
            "dirs": quick_links + drives,
            "files": [],
        }

    target = Path(dir).resolve()
    if not target.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {target}")

    dirs: list[str] = []
    files: list[dict] = []

    try:
        for entry in sorted(
            target.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower())
        ):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                dirs.append(str(entry))
            elif entry.suffix.lower() in (".md", ".markdown", ".txt"):
                files.append(
                    {
                        "name": entry.name,
                        "path": str(entry),
                        "size": entry.stat().st_size,
                    }
                )
    except PermissionError:
        raise HTTPException(status_code=403, detail=f"Permission denied: {target}")

    return {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "dirs": dirs,
        "files": files,
    }


def _build_splitter(mode: str, min_chars: int, ideal_chars: int, max_chars: int) -> RuleSplitter:
    resolved_mode = (mode or "fast").lower()
    if resolved_mode == "fast":
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    load_dotenv()
    model = os.getenv("MD_SPLITTER_MODEL")
    if not model:
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    try:
        get_litellm_completion()
        config = load_llm_config(
            model=model,
            api_key=os.getenv("MD_SPLITTER_API_KEY"),
            api_base=os.getenv("MD_SPLITTER_API_BASE_URL"),
        )
    except Exception:
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    if not config.api_key:
        return RuleSplitter(
            min_chars=min_chars,
            ideal_chars=ideal_chars,
            max_chars=max_chars,
        )

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    splitter_cls = FastLLMSplitter if resolved_mode == "balanced" else LLMSplitter
    return splitter_cls(
        min_chars=min_chars,
        ideal_chars=ideal_chars,
        max_chars=max_chars,
        adapter=LiteLLMAdapter(config),
        cache=FileCache(_CACHE_DIR),
    )


def _mode_label(splitter: RuleSplitter) -> str:
    if isinstance(splitter, FastLLMSplitter):
        return "balanced"
    if isinstance(splitter, LLMSplitter):
        return "deep"
    return "fast"
