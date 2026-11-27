"""Stage-4 entry point: bootstrap the book's CanonArc Series Bible and glossary exports."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from book_translator.core.constants import (
    DEFAULT_CANONARC_PROFILE,
    DEFAULT_SOURCE_LANGUAGE,
    DEFAULT_TARGET_LANGUAGE,
)

from .artifacts import resolve_sentences_dir
from .execute import execute_glossary
from .records import (
    ChapterGlossary,
    ChapterPlan,
    ChapterStartHook,
    Clock,
    GlossaryResult,
    GlossaryTerm,
    ProgressHook,
    chapter_kind,
    select_chapters,
)


def run_glossary(
    chapters_path: str,
    output_dir: str | None = None,
    *,
    sentences_dir: str | None = None,
    sentences: str = "unique",
    source_language: str = DEFAULT_SOURCE_LANGUAGE,
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    book_title: str = "",
    settings: Any = None,
    settings_factory: Callable[[], Any] | None = None,
    include_front_matter: bool = False,
    include_back_matter: bool = False,
    save: bool = True,
    dry_run: bool = False,
    limit: int | None = None,
    progress: ProgressHook | None = None,
    chapter_start: ChapterStartHook | None = None,
    clock: Clock = time.perf_counter,
    canonarc_profile: str = DEFAULT_CANONARC_PROFILE,
    canonarc_db: str | Path | None = None,
    series_bible: str | Path | None = None,
    canonarc_client: Any = None,
    inflection_generator: Any = None,
) -> GlossaryResult:
    """Bootstrap the CanonArc Series Bible and export glossary.json / glossary.csv / glossary.md."""
    return execute_glossary(
        chapters_path,
        output_dir,
        sentences_dir=sentences_dir,
        sentences=sentences,
        source_language=source_language,
        target_language=target_language,
        book_title=book_title,
        settings=settings,
        settings_factory=settings_factory,
        include_front_matter=include_front_matter,
        include_back_matter=include_back_matter,
        save=save,
        dry_run=dry_run,
        limit=limit,
        progress=progress,
        chapter_start=chapter_start,
        clock=clock,
        canonarc_profile=canonarc_profile,
        canonarc_db=canonarc_db,
        series_bible=series_bible,
        canonarc_client=canonarc_client,
        inflection_generator=inflection_generator,
    )


__all__ = [
    "ChapterGlossary",
    "ChapterPlan",
    "ChapterStartHook",
    "GlossaryResult",
    "GlossaryTerm",
    "ProgressHook",
    "chapter_kind",
    "resolve_sentences_dir",
    "run_glossary",
    "select_chapters",
]
