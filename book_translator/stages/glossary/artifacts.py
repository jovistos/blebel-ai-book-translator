"""Evidence lookup and Stage 4 CanonArc glossary artifact writers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from book_translator.core.artifacts import write_manifest
from book_translator.core.constants import GLOSSARY_MANIFEST_FILENAME
from book_translator.core.errors import ToolError
from book_translator.documents.chapters import reduced_dir, unique_dir

from .records import ChapterGlossary, GlossaryResult


def resolve_sentences_dir(
    chapters_path: Path, *, sentences_dir: str | None, sentences: str
) -> Path:
    """Where the sentences to mine come from: explicit, or the sibling folder.

    ``unique`` prefers ``04-reduced-unique/`` and falls back to ``04-reduced/``
    when the first-mention folder was never written. ``reduced`` goes straight
    to ``04-reduced/``.
    """
    if sentences_dir:
        folder = Path(sentences_dir).expanduser()
        if not _has_markdown(folder):
            raise ToolError(f"no sentence files in {folder}")
        return folder
    wanted = str(sentences or "unique").strip().lower()
    if wanted not in {"unique", "reduced"}:
        raise ToolError(f"unknown sentences source {sentences!r}; use 'unique' or 'reduced'")
    candidates = (
        [unique_dir(chapters_path), reduced_dir(chapters_path)]
        if wanted == "unique"
        else [reduced_dir(chapters_path)]
    )
    for folder in candidates:
        if _has_markdown(folder):
            return folder
    looked = " and ".join(str(folder) for folder in candidates)
    raise ToolError(
        f"no reduced sentences found in {looked} — run `dictionary` first, "
        "or point --sentences-in at the folder that holds them"
    )


def _has_markdown(folder: Path) -> bool:
    return folder.is_dir() and any(
        path.is_file() and not path.name.startswith("_") for path in folder.glob("*.md")
    )


def _book_title(source_file: str, chapters_path: Path) -> str:
    """The book's name, for the prompt: the source filename without its suffix."""
    from book_translator.documents.text import book_title_from_source

    return book_title_from_source(source_file, chapters_path)


def write_glossary_manifest(
    out_dir: Path,
    result: GlossaryResult,
    records: Sequence[ChapterGlossary] | None = None,
) -> Path:
    """The run's bookkeeping: per chapter, what it cost and what it added."""
    if records is None:
        records = []
    payload: dict[str, Any] = {
        "stage": "glossary",
        "ok": result.ok,
        "dry_run": result.dry_run,
        "limited": result.limited,
        "resumed": result.resumed,
        "book_title": result.book_title,
        "source_file": result.source_file,
        "source_language": result.source_language,
        "target_language": result.target_language,
        "provider": result.provider,
        "model": result.model,
        "extractor": result.extractor,
        "chapters_path": result.chapters_path,
        "sentences_dir": result.sentences_dir,
        "settings": result.settings,
        "chapter_count": result.chapter_count,
        "body_chapter_count": result.body_chapter_count,
        "processed_count": result.processed_count,
        "skipped_count": result.skipped_count,
        "reused_count": result.reused_count,
        "entry_count": result.entry_count,
        "categories": result.categories,
        "tokens": result.tokens,
        "timing": result.timing,
        "conflicts": result.conflicts,
        "files": [record.record() for record in records],
        "errors": result.errors,
    }
    return write_manifest(out_dir, GLOSSARY_MANIFEST_FILENAME, payload)


def _timing(records: Sequence[ChapterGlossary], *, run_seconds: float) -> dict[str, float]:
    """Wall clock and model call accounting."""
    called = [record for record in records if record.models_called]
    model_seconds = sum(record.elapsed_seconds for record in called)
    total_attempts = sum(record.attempts for record in records)
    return {
        "run_seconds": round(float(run_seconds), 4),
        "model_seconds": round(float(model_seconds), 4),
        "seconds_per_chapter": round(model_seconds / len(called), 4) if called else 0.0,
        "model_calls": total_attempts,
    }


__all__ = [
    "_book_title",
    "_timing",
    "resolve_sentences_dir",
    "write_glossary_manifest",
]
