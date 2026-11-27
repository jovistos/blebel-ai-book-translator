"""Stage 4 glossary execution via CanonArc Series Bible bootstrapping."""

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
from book_translator.core.run import RunContext
from book_translator.documents.chapters import discover_chapters, glossary_dir
from book_translator.documents.manifest import load_split_manifest

from .artifacts import _book_title, _timing, resolve_sentences_dir
from .canonarc_build import execute_glossary_canonarc
from .records import (
    ChapterStartHook,
    Clock,
    GlossaryResult,
    ProgressHook,
    select_chapters,
)


def execute_glossary(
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
    """Build the Stage 4 Series Bible and glossary exports using CanonArc."""
    del chapter_start
    chapters = discover_chapters(chapters_path)
    limited = bool(limit is not None and 0 < int(limit) < len(chapters))
    context = RunContext(
        clock=clock,
        dry_run=dry_run,
        settings=settings,
        limited=limited,
        progress=progress,
    )
    if limit is not None and int(limit) > 0:
        chapters = chapters[: int(limit)]
    plans = select_chapters(
        chapters,
        include_front_matter=include_front_matter,
        include_back_matter=include_back_matter,
    )
    source_dir = Path(chapters_path).expanduser()
    out_dir = Path(output_dir).expanduser() if output_dir else glossary_dir(source_dir)

    manifest = load_split_manifest(source_dir)
    source_file = str(manifest.get("source_file") or manifest.get("source_path") or "")
    title = book_title or _book_title(source_file, source_dir)

    profile = str(canonarc_profile or DEFAULT_CANONARC_PROFILE).strip().lower()
    if profile == "off" and canonarc_client is None:
        processable = [plan for plan in plans if plan.will_process]
        return context.finish(
            GlossaryResult(
                ok=True,
                chapters_path=str(source_dir),
                sentences_dir=str(sentences_dir or ""),
                output_dir=str(out_dir),
                source_language=str(source_language),
                target_language=str(target_language),
                source_file=source_file,
                book_title=title,
                extractor="off",
                chapter_count=len(plans),
                body_chapter_count=len(processable),
                processed_count=0,
                ok_count=0,
                skipped_count=len(plans),
                reused_count=0,
                entry_count=0,
                dry_run=dry_run,
                limited=limited,
                save=save,
                resumed=False,
                settings={"canonarc_profile": "off"},
                timing=_timing([], run_seconds=context.elapsed()),
            )
        )

    sentences_path = resolve_sentences_dir(
        source_dir, sentences_dir=sentences_dir, sentences=sentences
    )

    return execute_glossary_canonarc(
        plans=plans,
        source_dir=source_dir,
        sentences_path=sentences_path,
        out_dir=out_dir,
        source_file=source_file,
        title=title,
        source_language=source_language,
        target_language=target_language,
        canonarc_profile=profile if profile != "off" else DEFAULT_CANONARC_PROFILE,
        canonarc_db=canonarc_db,
        series_bible=series_bible,
        canonarc_client=canonarc_client,
        inflection_generator=inflection_generator,
        settings=settings,
        settings_factory=settings_factory,
        save=save,
        dry_run=dry_run,
        limited=limited,
        context=context,
    )


__all__ = ["execute_glossary"]
