"""The ordered chunk translation loop."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any

from book_translator.core.errors import ConfigError, TranslationError
from book_translator.core.llm import TokenUsage
from book_translator.documents.chunks import chunk_glossary_filename
from book_translator.documents.images import (
    IMAGE_TOKEN_RE,
    protect_images,
    restore_images,
    strip_images,
)
from book_translator.documents.text import preserve_trailing_newlines
from book_translator.stages.postprocess.titles import chapter_number, render_heading

from .plan import TranslationPlan
from .prompts import build_chunk_prompt
from .records import ChunkTranslation, GlossaryRow
from .support import (
    _carried_records,
    _context_tail,
    _debug_payload,
    _finish_record,
    _head_paragraphs,
    _load_existing_translation,
    _preceding_translation,
    _previous_usage,
    _snapshot_manifest,
    _tail_paragraphs,
    _totals,
    _update_debug_answer,
    _write_prompt_files,
    _write_translation_file,
    load_chunk_glossary_rows,
    prepare_chunk_title_drop,
)


@dataclass
class LoopOutcome:
    records: list[ChunkTranslation] = field(default_factory=list)
    totals: TokenUsage = field(default_factory=TokenUsage)
    errors: list[str] = field(default_factory=list)
    settings_payload: dict[str, Any] = field(default_factory=dict)


def _glossary_rows_from_context(ctx: Any) -> list[GlossaryRow]:
    rows: list[GlossaryRow] = []
    for entity in getattr(ctx, "entities", ()) or ():
        target_name = str(entity.base_attributes.get("target_name") or "").strip()
        if not target_name:
            continue
        rows.append(
            GlossaryRow(
                term=str(entity.canonical_name),
                translation=target_name,
                category=str(entity.kind or "term"),
            )
        )
    return rows


def translate_chunks(plan: TranslationPlan) -> LoopOutcome:
    if plan.pending and not plan.dry_run and plan.save:
        plan.out_dir.mkdir(parents=True, exist_ok=True)
        if plan.write_prompts:
            plan.prompt_dir.mkdir(parents=True, exist_ok=True)

    records: list[ChunkTranslation] = []
    totals = (
        _previous_usage(plan.previous_manifest)
        if plan.resumed
        else TokenUsage()
    )
    errors: list[str] = []
    previous_translation, previous_chapter = _preceding_translation(
        plan.inputs, plan.out_dir
    )
    completed = 0
    all_chunks = plan.all_inputs or plan.inputs
    all_chunks_by_index = {c.global_index: c for c in all_chunks}
    engine = plan.canonarc_engine
    active_chapter = ""
    chapter_start_step: int | None = None
    last_committed_step: int | None = None

    try:
        for position, (chunk, is_reused) in enumerate(
            zip(plan.inputs, plan.reused, strict=True), start=1
        ):
            step_num = chunk.global_index + 1

            # Chapter-boundary episode consolidation in `full` CanonArc profile
            if (
                engine is not None
                and plan.canonarc_profile == "full"
                and active_chapter
                and chunk.chapter_filename != active_chapter
                and chapter_start_step is not None
                and last_committed_step is not None
                and last_committed_step >= chapter_start_step
            ):
                with contextlib.suppress(Exception):
                    engine.consolidate_chapter(
                        chapter_id=active_chapter,
                        start_step=chapter_start_step,
                        end_step=last_committed_step,
                        timeline_id=plan.canonarc_timeline,
                    )
                chapter_start_step = step_num
            if not active_chapter or chunk.chapter_filename != active_chapter:
                active_chapter = chunk.chapter_filename
                chapter_start_step = step_num

            if plan.scope == "chunk":
                rows = load_chunk_glossary_rows(
                    plan.resolved_chunk_glossary / chunk_glossary_filename(chunk.filename)
                )
                glossary_missing = rows is None
                terms = rows or []
            elif plan.scope == "canonarc":
                terms = []
                glossary_missing = False
            else:
                terms = list(plan.book_rows)
                glossary_missing = False

            # Pictures are not continuity context: drop them so the model cannot
            # copy an image from the previous chunk into this one.
            if plan.context_size > 0:
                context_text = _context_tail(
                    strip_images(previous_translation),
                    plan.context_size,
                    max_sentences=plan.anchor_sentences,
                )
                context_chapter = previous_chapter if context_text else ""

                # Preceding source overlap (same chapter only)
                prev_source_text = ""
                if chunk.chunk_index > 0 and chunk.global_index > 0:
                    prev_cand = all_chunks_by_index.get(chunk.global_index - 1)
                    if prev_cand and prev_cand.chapter_filename == chunk.chapter_filename:
                        prev_source_text = _tail_paragraphs(
                            prev_cand.text, count=plan.prev_source_paragraphs
                        )

                # Following source overlap (same chapter only)
                next_source_text = ""
                next_cand = all_chunks_by_index.get(chunk.global_index + 1)
                if next_cand and next_cand.chapter_filename == chunk.chapter_filename:
                    next_source_text = _head_paragraphs(
                        next_cand.text, count=plan.next_source_paragraphs
                    )
            else:
                context_text = ""
                context_chapter = ""
                prev_source_text = ""
                next_source_text = ""

            record = ChunkTranslation(
                chunk=chunk,
                terms=terms,
                glossary_missing=glossary_missing,
                context_chars=len(context_text),
                source_chars=len(chunk.text),
                resume_key=plan.resume_keys[chunk.filename],
            )

            toc_title = (
                plan.toc_titles.get(chunk.chapter_filename, "")
                if chunk.chunk_index == 0
                else ""
            )
            if toc_title:
                prefix_text, text_to_translate, title_level, dropped_title = (
                    prepare_chunk_title_drop(
                        chunk.text,
                        toc_title,
                        chapter_number=chapter_number(chunk.chapter_filename),
                    )
                )
            else:
                prefix_text = ""
                text_to_translate = chunk.text
                title_level = 1
                dropped_title = ""

            # The model never sees a real image path: each reference becomes a
            # [[IMG_n]] marker, and the marker is restored before the file is written.
            protected_text, image_map = protect_images(text_to_translate)
            prose_text = IMAGE_TOKEN_RE.sub("", protected_text)
            records.append(record)
            if glossary_missing:
                record.log.append(
                    f"glossary: no file for this chunk in {plan.resolved_chunk_glossary}; "
                    "translating without it"
                )

            if is_reused:
                record.reused = True
                _load_existing_translation(record, plan.out_dir / chunk.filename)
                if record.translation and strip_images(record.translation).strip():
                    previous_translation = record.translation
                    previous_chapter = chunk.chapter_filename
                completed += 1
                _snapshot_manifest(
                    plan.out_dir,
                    records,
                    source_language=plan.source_language,
                    target_language=plan.target_language,
                    tokens=totals,
                    enabled=plan.write_manifest and plan.save and not plan.dry_run,
                    extra_files=_carried_records(
                        plan.carried_from,
                        {record.chunk.filename for record in records},
                        plan.out_dir,
                    ),
                )
                plan.context.emit(record.to_dict(), completed, len(plan.inputs))
                continue

            image_only = bool(image_map) and not any(ch.isalnum() for ch in prose_text)
            if not text_to_translate.strip() or image_only:
                if toc_title:
                    rendered_heading = render_heading(toc_title, title_level)
                    heading_part = (
                        f"{prefix_text.rstrip()}\n\n{rendered_heading}\n\n"
                        if prefix_text.strip()
                        else f"{rendered_heading}\n\n"
                    )
                    if image_only:
                        restored_images, _, _ = restore_images(protected_text, image_map)
                        record.translation = preserve_trailing_newlines(
                            heading_part + restored_images, chunk.text
                        )
                        record.log.append(
                            f"chapter title {dropped_title!r} replaced with TOC title {toc_title!r} — image-only prose"
                        )
                    else:
                        record.translation = preserve_trailing_newlines(heading_part, chunk.text)
                        record.log.append(
                            f"chapter title {dropped_title!r} replaced with TOC title {toc_title!r} — no remaining prose to translate"
                        )
                else:
                    record.translation = chunk.text
                    record.log.append(
                        "image-only chunk — passed through unchanged to keep its picture(s)"
                        if image_only
                        else "empty chunk — nothing to translate"
                    )
                if engine is not None:
                    with engine.step_transaction(
                        step=step_num,
                        text=protected_text,
                        timeline_id=plan.canonarc_timeline,
                        lang=plan.target_language,
                        content_hash=record.resume_key,
                    ) as tx:
                        tx.commit()
                        last_committed_step = step_num
                _finish_record(record, record.translation)
                if not plan.dry_run and plan.save:
                    _write_translation_file(plan.out_dir, record)
                if record.translation and strip_images(record.translation).strip():
                    previous_translation = record.translation
                    previous_chapter = chunk.chapter_filename
                completed += 1
                _snapshot_manifest(
                    plan.out_dir,
                    records,
                    source_language=plan.source_language,
                    target_language=plan.target_language,
                    tokens=totals,
                    enabled=plan.write_manifest and plan.save and not plan.dry_run,
                    extra_files=_carried_records(
                        plan.carried_from,
                        {record.chunk.filename for record in records},
                        plan.out_dir,
                    ),
                )
                plan.context.emit(record.to_dict(), completed, len(plan.inputs))
                continue

            call_started = plan.clock()
            canonarc_trace: dict[str, Any] | None = None
            try:
                if plan.translator is None:  # pragma: no cover - guarded above
                    raise ConfigError("no translator was provided for the translation stage")

                if engine is not None:
                    with engine.step_transaction(
                        step=step_num,
                        text=protected_text,
                        prev_text=prev_source_text,
                        next_text=next_source_text,
                        timeline_id=plan.canonarc_timeline,
                        lang=plan.target_language,
                        content_hash=record.resume_key,
                    ) as tx:
                        canonarc_context = engine.format_context(tx.context)
                        record.terms = _glossary_rows_from_context(tx.context)
                        user_prompt = build_chunk_prompt(
                            chunk_index=position,
                            total_chunks=len(plan.inputs),
                            chunk_filename=chunk.filename,
                            chapter_filename=chunk.chapter_filename,
                            source_text=protected_text,
                            source_language=plan.source_language,
                            target_language=plan.target_language,
                            terms=record.terms,
                            canonarc_context=canonarc_context,
                            context_text=context_text,
                            context_chapter_filename=context_chapter,
                            prev_source_text=prev_source_text,
                            next_source_text=next_source_text,
                            book_title=plan.title,
                        )
                        record.debug = _debug_payload(
                            record,
                            system_prompt=plan.system_prompt,
                            user_prompt=user_prompt,
                            context_text=context_text,
                            context_chapter_filename=context_chapter,
                            prev_source_text=prev_source_text,
                            next_source_text=next_source_text,
                            source_language=plan.source_language,
                            target_language=plan.target_language,
                            scope=plan.scope,
                            chunk_glossary_path=str(plan.resolved_chunk_glossary),
                            glossary_path=str(plan.resolved_glossary),
                            provider=str(getattr(plan.settings, "provider", "") or ""),
                            model=str(getattr(plan.settings, "model", "") or ""),
                            translator=plan.translator_name,
                        )
                        record.debug["images"] = {
                            "count": len(image_map),
                            "markers": dict(image_map),
                        }
                        if toc_title:
                            record.debug["toc_title"] = toc_title
                            record.debug["dropped_title"] = dropped_title
                        if not plan.dry_run and plan.save and plan.write_prompts:
                            _write_prompt_files(plan.prompt_dir, record)

                        if plan.chunk_start is not None:
                            with contextlib.suppress(Exception):
                                plan.chunk_start(
                                    {
                                        "index": position,
                                        "total": len(plan.inputs),
                                        "done": completed,
                                        "filename": chunk.filename,
                                        "chapter_filename": chunk.chapter_filename,
                                        "tokens": totals.to_dict(),
                                    }
                                )

                        outcome = plan.translator.translate(
                            system_prompt=plan.system_prompt,
                            user_prompt=user_prompt,
                            source_text=protected_text,
                        )
                        total_attempts = int(outcome.attempts)
                        total_chunk_usage = outcome.usage
                        accepted_text = outcome.text
                        accepted_raw = outcome.raw_text
                        accepted_method = outcome.method
                        accepted_error = outcome.error
                        accepted_recovered = outcome.recovered

                        # Pre-commit QA audit + automatic repair retry
                        if plan.canonarc_audit_draft and plan.canonarc_audit_rules:
                            draft_report = tx.audit_draft(
                                accepted_text,
                                rules=plan.canonarc_audit_rules,
                                label="initial",
                            )
                            if not draft_report.passed:
                                repair_instructions = draft_report.format_repair_instructions()
                                if repair_instructions:
                                    record.log.append(
                                        f"canonarc audit caught {draft_report.error_count} error(s); retrying with repair instructions"
                                    )
                                    repair_prompt = (
                                        f"{user_prompt}\n\n"
                                        f"## Previous draft (for repair)\n\n{accepted_text}\n\n"
                                        f"## Audit repair instructions\n\n{repair_instructions}"
                                    )
                                    retry_outcome = plan.translator.translate(
                                        system_prompt=plan.system_prompt,
                                        user_prompt=repair_prompt,
                                        source_text=protected_text,
                                    )
                                    total_attempts += int(retry_outcome.attempts)
                                    total_chunk_usage += retry_outcome.usage
                                    accepted_text = retry_outcome.text
                                    accepted_raw = retry_outcome.raw_text
                                    accepted_method = retry_outcome.method
                                    accepted_error = retry_outcome.error or accepted_error
                                    accepted_recovered = retry_outcome.recovered or accepted_recovered
                                    retry_report = tx.audit_draft(
                                        accepted_text,
                                        rules=plan.canonarc_audit_rules,
                                        label="repair_1",
                                    )
                                    record.log.append(
                                        f"canonarc audit after repair: {'PASS' if retry_report.passed else f'FAIL ({retry_report.error_count} error(s))'}"
                                    )

                        restored, missing, duplicated = restore_images(accepted_text, image_map)
                        if missing or duplicated:
                            parts: list[str] = []
                            if missing:
                                parts.append(f"dropped {', '.join(missing)}")
                            if duplicated:
                                parts.append(f"repeated {', '.join(duplicated)}")
                            raise TranslationError(
                                "the translation did not preserve every image marker "
                                f"({'; '.join(parts)})"
                            )

                        if (
                            plan.canonarc_profile in ("state", "full")
                            and engine.extractor is not None
                        ):
                            tx.extract_and_commit(restored)
                        else:
                            tx.commit()

                        if plan.canonarc_profile == "full":
                            with contextlib.suppress(Exception):
                                tx.harvest_voice(restored)

                        last_committed_step = step_num

                    canonarc_trace = tx.to_trace_dict()
                    record.attempts = total_attempts
                    record.method = accepted_method
                    record.usage = total_chunk_usage
                    record.raw_answer = accepted_raw
                    totals += total_chunk_usage
                    outcome_error = accepted_error
                    outcome_recovered = accepted_recovered
                else:
                    user_prompt = build_chunk_prompt(
                        chunk_index=position,
                        total_chunks=len(plan.inputs),
                        chunk_filename=chunk.filename,
                        chapter_filename=chunk.chapter_filename,
                        source_text=protected_text,
                        source_language=plan.source_language,
                        target_language=plan.target_language,
                        terms=terms,
                        context_text=context_text,
                        context_chapter_filename=context_chapter,
                        prev_source_text=prev_source_text,
                        next_source_text=next_source_text,
                        book_title=plan.title,
                    )
                    record.debug = _debug_payload(
                        record,
                        system_prompt=plan.system_prompt,
                        user_prompt=user_prompt,
                        context_text=context_text,
                        context_chapter_filename=context_chapter,
                        prev_source_text=prev_source_text,
                        next_source_text=next_source_text,
                        source_language=plan.source_language,
                        target_language=plan.target_language,
                        scope=plan.scope,
                        chunk_glossary_path=str(plan.resolved_chunk_glossary),
                        glossary_path=str(plan.resolved_glossary),
                        provider=str(getattr(plan.settings, "provider", "") or ""),
                        model=str(getattr(plan.settings, "model", "") or ""),
                        translator=plan.translator_name,
                    )
                    record.debug["images"] = {
                        "count": len(image_map),
                        "markers": dict(image_map),
                    }
                    if toc_title:
                        record.debug["toc_title"] = toc_title
                        record.debug["dropped_title"] = dropped_title
                    if not plan.dry_run and plan.save and plan.write_prompts:
                        _write_prompt_files(plan.prompt_dir, record)

                    if plan.chunk_start is not None:
                        with contextlib.suppress(Exception):
                            plan.chunk_start(
                                {
                                    "index": position,
                                    "total": len(plan.inputs),
                                    "done": completed,
                                    "filename": chunk.filename,
                                    "chapter_filename": chunk.chapter_filename,
                                    "tokens": totals.to_dict(),
                                }
                            )

                    outcome = plan.translator.translate(
                        system_prompt=plan.system_prompt,
                        user_prompt=user_prompt,
                        source_text=protected_text,
                    )
                    record.attempts = int(outcome.attempts)
                    record.method = outcome.method
                    record.usage = outcome.usage
                    record.raw_answer = outcome.raw_text
                    totals += outcome.usage
                    outcome_error = outcome.error
                    outcome_recovered = outcome.recovered
                    restored, missing, duplicated = restore_images(outcome.text, image_map)
                    if missing or duplicated:
                        parts = []
                        if missing:
                            parts.append(f"dropped {', '.join(missing)}")
                        if duplicated:
                            parts.append(f"repeated {', '.join(duplicated)}")
                        raise TranslationError(
                            "the translation did not preserve every image marker "
                            f"({'; '.join(parts)})"
                        )

                if toc_title:
                    rendered_heading = render_heading(toc_title, title_level)
                    heading_part = (
                        f"{prefix_text.rstrip()}\n\n{rendered_heading}\n\n"
                        if prefix_text.strip()
                        else f"{rendered_heading}\n\n"
                    )
                    assembled = heading_part + restored.lstrip()
                    record.translation = preserve_trailing_newlines(assembled, chunk.text)
                    record.log.append(
                        f"chapter title {dropped_title!r} replaced with TOC title {toc_title!r}"
                    )
                else:
                    record.translation = preserve_trailing_newlines(restored, chunk.text)
                if outcome_error:
                    record.log.append(f"retried after: {outcome_error}")
                if outcome_recovered:
                    record.log.append("recovered the translation from malformed JSON")
                if canonarc_trace is not None:
                    record.debug["canonarc"] = canonarc_trace
                _finish_record(record, record.translation)
                if not plan.dry_run and plan.save:
                    _write_translation_file(plan.out_dir, record)
                    if plan.write_prompts:
                        _write_prompt_files(plan.prompt_dir, record)
                record.log.append(
                    f"translated {record.source_chars:,} -> {record.translation_chars:,} chars "
                    f"with {int(record.usage.total_tokens):,} token(s), "
                    f"{record.attempts} attempt(s)"
                )
                if record.translation and strip_images(record.translation).strip():
                    previous_translation = record.translation
                    previous_chapter = chunk.chapter_filename
            except Exception as exc:  # one bad chunk must not stop the book
                record.ok = False
                record.error = f"{type(exc).__name__}: {exc}"
                previous_translation = ""
                previous_chapter = ""
                failed_usage = getattr(exc, "usage", None)
                if isinstance(failed_usage, TokenUsage):
                    record.usage = failed_usage
                    totals += failed_usage
                record.attempts = int(getattr(exc, "attempts", 0) or 0)
                errors.append(f"{chunk.filename}: {record.error}")
                record.log.append(f"translation failed: {record.error}")
                if not plan.dry_run and plan.save:
                    _update_debug_answer(record)
                    if plan.write_prompts:
                        _write_prompt_files(plan.prompt_dir, record)
            record.elapsed_seconds = plan.clock() - call_started
            completed += 1
            _snapshot_manifest(
                plan.out_dir,
                records,
                source_language=plan.source_language,
                target_language=plan.target_language,
                tokens=totals,
                enabled=plan.write_manifest and plan.save and not plan.dry_run,
                extra_files=_carried_records(
                    plan.carried_from,
                    {record.chunk.filename for record in records},
                    plan.out_dir,
                ),
            )
            plan.context.emit(record.to_dict(), completed, len(plan.inputs))
    finally:
        if plan.canonarc_owns_engine and plan.canonarc_engine is not None:
            plan.canonarc_engine.close()

    settings_payload = dict(plan.settings_payload)
    settings_payload["json_only"] = bool(
        getattr(plan.translator, "json_only", False)
    )
    return LoopOutcome(
        records=records,
        totals=totals,
        errors=errors,
        settings_payload=settings_payload,
    )


def totals_payload(outcome: LoopOutcome) -> dict[str, int]:
    return _totals(outcome.records)


__all__ = ["LoopOutcome", "translate_chunks", "totals_payload"]
