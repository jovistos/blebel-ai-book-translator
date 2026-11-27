"""CanonArc Series Bible bootstrapping for Stage 4 (glossary)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from book_translator.core.artifacts import write_json
from book_translator.core.canonarc import (
    bootstrap_book_bible,
    canonarc_db_path,
    canonarc_entities_to_glossary_entries,
    import_canonarc,
    make_canonarc_client,
    make_canonarc_engine,
    normalize_canonarc_profile,
    sync_bible_into_engine,
)
from book_translator.core.constants import (
    CANONARC_BIBLE_JSON_FILENAME,
    GLOSSARY_FILENAME,
    GLOSSARY_MARKDOWN_FILENAME,
)
from book_translator.core.errors import ConfigError
from book_translator.core.languages import language_name
from book_translator.core.run import RunContext
from book_translator.documents.io import load_lines

from .artifacts import _timing, write_glossary_manifest
from .records import ChapterGlossary, ChapterPlan, GlossaryResult


def execute_glossary_canonarc(
    *,
    plans: Sequence[ChapterPlan],
    source_dir: Path,
    sentences_path: Path,
    out_dir: Path,
    source_file: str,
    title: str,
    source_language: str,
    target_language: str,
    canonarc_profile: str,
    canonarc_db: str | Path | None = None,
    series_bible: str | Path | None = None,
    canonarc_client: Any = None,
    inflection_generator: Any = None,
    settings: Any = None,
    settings_factory: Callable[[], Any] | None = None,
    save: bool = True,
    dry_run: bool = False,
    limited: bool = False,
    context: RunContext,
) -> GlossaryResult:
    """Build the Stage 4 Series Bible using ``canonarc.bootstrap_bible()``."""
    ca = import_canonarc()
    profile = normalize_canonarc_profile(canonarc_profile)
    if profile == "off":
        profile = "lexicon"

    processable = [plan for plan in plans if plan.will_process]
    db_file = canonarc_db_path(source_dir, canonarc_db)

    if dry_run:
        return GlossaryResult(
            ok=True,
            chapters_path=str(source_dir),
            sentences_dir=str(sentences_path),
            output_dir=str(out_dir),
            source_language=str(source_language),
            target_language=str(target_language),
            source_file=source_file,
            book_title=title,
            extractor="canonarc:BibleBuilder",
            provider=str(getattr(settings, "provider", "") or ""),
            model=str(getattr(settings, "model", "") or ""),
            chapter_count=len(plans),
            body_chapter_count=len(processable),
            processed_count=len(processable),
            ok_count=0,
            skipped_count=len(plans) - len(processable),
            reused_count=0,
            entry_count=0,
            dry_run=True,
            limited=limited,
            save=save,
            resumed=False,
            settings={
                "canonarc_profile": profile,
                "canonarc_db": str(db_file),
                "series_bible": str(series_bible) if series_bible else None,
            },
            tokens={},
            categories={},
            conflicts=[],
            timing=_timing([], run_seconds=context.elapsed()),
            chapters=[],
            entries=[],
            errors=[],
        )

    client = canonarc_client
    if client is None:
        if settings is None and settings_factory is not None:
            settings = settings_factory()
        if settings is None:
            raise ConfigError(
                "CanonArc glossary stage needs a model: pass settings (provider/model) or canonarc_client"
            )
        client = make_canonarc_client(settings)

    sections: list[Any] = []
    records: list[ChapterGlossary] = []
    for plan in plans:
        chapter = plan.chapter
        if not plan.will_process:
            records.append(
                ChapterGlossary(
                    index=plan.index,
                    body_index=plan.body_index,
                    chapter_id=chapter.chapter_id,
                    filename=chapter.filename,
                    title=plan.title,
                    kind=plan.kind,
                    skipped=True,
                    ok=True,
                )
            )
            continue
        sent_file = sentences_path / chapter.filename
        if not sent_file.is_file():
            records.append(
                ChapterGlossary(
                    index=plan.index,
                    body_index=plan.body_index,
                    chapter_id=chapter.chapter_id,
                    filename=chapter.filename,
                    title=plan.title,
                    kind=plan.kind,
                    sentences_path=str(sent_file),
                    ok=False,
                    error=f"no reduced chapter at {sent_file}",
                )
            )
            continue
        lines = [line.rstrip() for line in load_lines(sent_file) if line.strip()]
        text = "\n".join(lines)
        if text.strip():
            sections.append(
                ca.BibleSection(
                    section_id=chapter.filename,
                    title=plan.title or None,
                    text=text,
                )
            )
        records.append(
            ChapterGlossary(
                index=plan.index,
                body_index=plan.body_index,
                chapter_id=chapter.chapter_id,
                filename=chapter.filename,
                title=plan.title,
                kind=plan.kind,
                sentences_path=str(sent_file),
                output_lines=len(lines),
                source_chars=len(text),
                chunks=1,
                models_called=1 if text.strip() else 0,
                ok=True,
            )
        )

    target_name = language_name(target_language)
    instructions = (
        f"Provide natural, consistent {target_name} renderings in `target_name`. "
        "Include `gender` and `declension` for inflected languages where applicable."
    )

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)

    engine = make_canonarc_engine(
        db_file if save else ":memory:",
        profile=profile,
        extractor=client,
    )
    try:
        if series_bible is not None and str(series_bible).strip():
            sync_bible_into_engine(
                engine,
                None,
                target_language=target_language,
                series_bible=series_bible,
                inflection_generator=inflection_generator,
                step=0,
            )

        cache_dir = (out_dir / ".canonarc_cache") if save else None
        boot = bootstrap_book_bible(
            engine,
            sections,
            source_language=source_language,
            target_language=target_language,
            book_title=title,
            cache_dir=cache_dir,
            export_dir=out_dir if save else None,
            instructions=instructions,
            client=client,
            inflection_generator=inflection_generator,
            step=0,
        )

        entries = canonarc_entities_to_glossary_entries(engine, at_step=0)
    finally:
        engine.close()

    categories: dict[str, int] = {}
    for row in entries:
        cat = str(row.get("category") or "term")
        categories[cat] = categories.get(cat, 0) + 1

    conflicts = [c.model_dump() for c in boot.draft.conflicts]
    dup_candidates = [c.model_dump() for c in boot.duplicate_candidates]
    usage_dict = boot.draft.usage.to_dict() if hasattr(boot.draft, "usage") else {}

    result = GlossaryResult(
        ok=all(r.ok for r in records),
        chapters_path=str(source_dir),
        sentences_dir=str(sentences_path),
        output_dir=str(out_dir),
        source_language=str(source_language),
        target_language=str(target_language),
        source_file=source_file,
        book_title=title,
        extractor="canonarc:BibleBuilder",
        provider=str(getattr(settings, "provider", "") or ""),
        model=str(getattr(settings, "model", "") or ""),
        chapter_count=len(plans),
        body_chapter_count=len(processable),
        processed_count=len(sections),
        ok_count=sum(1 for r in records if r.ok and not r.skipped),
        skipped_count=sum(1 for r in records if r.skipped),
        reused_count=0,
        entry_count=len(entries),
        dry_run=dry_run,
        limited=limited,
        save=save,
        resumed=False,
        settings={
            "canonarc_profile": profile,
            "canonarc_db": str(db_file) if save else ":memory:",
            "canonarc_bible_json": str(out_dir / CANONARC_BIBLE_JSON_FILENAME) if save else "",
            "series_bible": str(series_bible) if series_bible else None,
            "cache_hits": int(boot.draft.cache_hits),
            "api_calls": int(boot.draft.api_calls),
            "duplicate_candidates": dup_candidates,
        },
        tokens=usage_dict,
        categories=dict(sorted(categories.items())),
        conflicts=conflicts,
        timing=_timing(records, run_seconds=context.elapsed()),
        chapters=[r.record() for r in records],
        entries=entries,
        errors=[f"{r.filename}: {r.error}" for r in records if r.error],
    )

    if save:
        glossary_json_path = out_dir / GLOSSARY_FILENAME
        write_json(
            glossary_json_path,
            {
                "source_file": source_file,
                "book_title": title,
                "source_language": source_language,
                "target_language": target_language,
                "canonarc_db": str(db_file),
                "entry_count": len(entries),
                "categories": result.categories,
                "entries": entries,
            },
        )
        result.glossary_path = str(glossary_json_path)
        result.markdown_path = str(out_dir / GLOSSARY_MARKDOWN_FILENAME)
        result.manifest_path = str(write_glossary_manifest(out_dir, result, records))

    return context.finish(result)


__all__ = ["execute_glossary_canonarc"]
