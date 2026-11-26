"""Post-translation continuity & localization QA audit backed by CanonArc.

Scans every translated body chunk against the book's ``canonarc.sqlite`` state
using deterministic localization and continuity rules (exonym leaks, target
term compliance, script consistency, placeholder preservation, omission guards,
register flips) plus near-duplicate entity discovery.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from book_translator.core.canonarc import (
    build_translation_audit_rules,
    canonarc_db_path,
    make_canonarc_engine,
    normalize_canonarc_profile,
    sync_bible_into_engine,
)
from book_translator.core.constants import (
    AUDIT_REPORT_CSV_FILENAME,
    AUDIT_REPORT_JSON_FILENAME,
    AUDIT_REPORT_TEXT_FILENAME,
    DEFAULT_CANONARC_TIMELINE,
    DEFAULT_TARGET_LANGUAGE,
)
from book_translator.documents.chapters import translations_dir
from book_translator.documents.chunks import (
    discover_chunk_inputs,
    resolve_glossary_path,
)
from book_translator.documents.images import protect_images
from book_translator.documents.layout import book_root

Clock = Callable[[], float]


@dataclass
class AuditStageResult:
    """Outcome of a post-translation CanonArc continuity audit."""

    ok: bool
    passed: bool
    chunks_path: str
    translations_path: str
    canonarc_db: str
    timeline_id: str = DEFAULT_CANONARC_TIMELINE
    target_language: str = DEFAULT_TARGET_LANGUAGE
    steps_audited: int = 0
    error_count: int = 0
    warning_count: int = 0
    info_count: int = 0
    duplicate_candidates: list[dict[str, Any]] = field(default_factory=list)
    rules_executed: list[str] = field(default_factory=list)
    json_report_path: str = ""
    text_report_path: str = ""
    csv_report_path: str = ""
    summary: str = ""
    elapsed_seconds: float = 0.0
    issues: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "passed": self.passed,
            "chunks_path": self.chunks_path,
            "translations_path": self.translations_path,
            "canonarc_db": self.canonarc_db,
            "timeline_id": self.timeline_id,
            "target_language": self.target_language,
            "steps_audited": self.steps_audited,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "duplicate_candidates": list(self.duplicate_candidates),
            "rules_executed": list(self.rules_executed),
            "json_report_path": self.json_report_path,
            "text_report_path": self.text_report_path,
            "csv_report_path": self.csv_report_path,
            "summary": self.summary,
            "elapsed_seconds": round(self.elapsed_seconds, 4),
            "issues": list(self.issues),
        }


def run_audit(
    chunks_path: str | Path,
    *,
    translations_path: str | Path | None = None,
    glossary_path: str | Path | None = None,
    canonarc_db: str | Path | None = None,
    canonarc_profile: str = "lexicon",
    timeline_id: str = DEFAULT_CANONARC_TIMELINE,
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    series_bible: str | Path | None = None,
    engine: Any = None,
    rules: Sequence[Any] | None = None,
    expected_script: str | None = None,
    save: bool = True,
    fail_on_error: bool = False,
    clock: Clock = time.perf_counter,
) -> AuditStageResult:
    """Audit all translated chunks against ``canonarc.sqlite`` and export QA reports."""
    started = clock()
    inputs, source_dir = discover_chunk_inputs(str(chunks_path))
    trans_dir = (
        Path(translations_path).expanduser()
        if translations_path
        else translations_dir(source_dir)
    )
    root = book_root(source_dir)
    db_file = canonarc_db_path(source_dir, canonarc_db)

    profile = normalize_canonarc_profile(canonarc_profile)
    if profile == "off":
        profile = "lexicon"

    owns_engine = engine is None
    active_engine = engine
    if active_engine is None:
        active_engine = make_canonarc_engine(
            db_file,
            profile=profile,
            timeline_id=timeline_id,
        )
        resolved_glossary = resolve_glossary_path(glossary_path, source_dir)
        sync_bible_into_engine(
            active_engine,
            resolved_glossary,
            target_language=target_language,
            series_bible=series_bible,
            step=0,
        )

    try:
        step_to_chunk = {chunk.global_index + 1: chunk for chunk in inputs}
        available_steps: list[int] = []
        for step, chunk in sorted(step_to_chunk.items()):
            if (trans_dir / chunk.filename).is_file():
                available_steps.append(step)

        def _text_provider(step: int) -> tuple[str, str] | None:
            chunk = step_to_chunk.get(step)
            if chunk is None:
                return None
            translated_file = trans_dir / chunk.filename
            if not translated_file.is_file():
                return None
            src_protected, _ = protect_images(chunk.text)
            tgt_text = translated_file.read_text(encoding="utf-8")
            tgt_protected, _ = protect_images(tgt_text)
            return (src_protected, tgt_protected)

        audit_rules = (
            list(rules)
            if rules is not None
            else build_translation_audit_rules(
                target_language,
                expected_script=expected_script,
            )
        )

        report = active_engine.audit_timeline(
            timeline_id=timeline_id,
            from_step=min(available_steps) if available_steps else 1,
            to_step=max(available_steps) if available_steps else None,
            text_provider=_text_provider,
            rules=audit_rules,
            lang=target_language,
        )
        duplicates = [
            cand.model_dump()
            for cand in active_engine.find_duplicate_candidates(timeline_id=timeline_id)
        ]
    finally:
        if owns_engine and active_engine is not None:
            active_engine.close()

    json_path = ""
    text_path = ""
    csv_path = ""
    if save:
        root.mkdir(parents=True, exist_ok=True)
        j_out = root / AUDIT_REPORT_JSON_FILENAME
        t_out = root / AUDIT_REPORT_TEXT_FILENAME
        c_out = root / AUDIT_REPORT_CSV_FILENAME
        report.export(j_out, format="json")
        report.export(t_out, format="text")
        report.export(c_out, format="csv")
        json_path = str(j_out)
        text_path = str(t_out)
        csv_path = str(c_out)

    passed = bool(report.passed)
    ok = passed if fail_on_error else True
    return AuditStageResult(
        ok=ok,
        passed=passed,
        chunks_path=str(source_dir),
        translations_path=str(trans_dir),
        canonarc_db=str(db_file),
        timeline_id=timeline_id,
        target_language=target_language,
        steps_audited=len(report.steps_audited),
        error_count=int(report.error_count),
        warning_count=int(report.warning_count),
        info_count=int(report.info_count),
        duplicate_candidates=duplicates,
        rules_executed=list(report.rules_executed),
        json_report_path=json_path,
        text_report_path=text_path,
        csv_report_path=csv_path,
        summary=report.summary(),
        elapsed_seconds=clock() - started,
        issues=[issue.model_dump() for issue in report.issues],
    )


__all__ = ["AuditStageResult", "run_audit"]
