"""audit command: post-translation continuity & localization QA powered by CanonArc."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from book_translator.core.constants import (
    CANONARC_PROFILES,
    DEFAULT_CANONARC_TIMELINE,
    DEFAULT_TARGET_LANGUAGE,
)
from book_translator.core.errors import ConfigError, MissingDependencyError, ToolError
from book_translator.documents.chapters import (
    chunks_dir,
    glossary_dir,
    has_chunk_files,
    translations_dir,
)

from .. import parents
from ..common import _command_paths, _command_text_dir, _print_json


def add_parser(sub: Any) -> None:
    """Register the ``audit`` command parser."""
    p_audit = sub.add_parser(
        "audit",
        help="run deterministic continuity & localization QA over translated chunks "
        "using CanonArc (exonym leaks, target terms, script, placeholders, omissions)",
    )
    parents.add_book(p_audit, required=False)
    p_audit.add_argument(
        "--out",
        "-o",
        default=None,
        help="chapter folder anchor (default: data/output/<book>/03-preprocessed or 02-chapters)",
    )
    p_audit.add_argument(
        "--chunks-in",
        default=None,
        help="stage-5 chunks folder (default: data/output/<book>/05-chunks)",
    )
    p_audit.add_argument(
        "--translations-in",
        default=None,
        help="stage-8 translations folder (default: data/output/<book>/08-translations)",
    )
    p_audit.add_argument(
        "--glossary-in",
        default=None,
        help="stage-4 glossary folder (default: data/output/<book>/04-glossary)",
    )
    p_audit.add_argument(
        "--canonarc-db",
        default=None,
        help="path to canonarc.sqlite (default: data/output/<book>/canonarc.sqlite)",
    )
    p_audit.add_argument(
        "--canonarc-profile",
        choices=[p for p in CANONARC_PROFILES if p != "off"],
        default="lexicon",
        help="CanonArc tier profile for auditing (default: lexicon)",
    )
    p_audit.add_argument(
        "--canonarc-timeline",
        default=DEFAULT_CANONARC_TIMELINE,
        help=f"CanonArc timeline to audit (default: {DEFAULT_CANONARC_TIMELINE})",
    )
    p_audit.add_argument(
        "--series-bible",
        default=None,
        help="optional Step-0 Series Bible (JSON/CSV) to sync before auditing",
    )
    p_audit.add_argument(
        "--target-language",
        "-t",
        default=DEFAULT_TARGET_LANGUAGE,
        help=f"target language code (default: {DEFAULT_TARGET_LANGUAGE})",
    )
    p_audit.add_argument(
        "--expected-script",
        default=None,
        help="override expected writing script (e.g. 'latin', 'cyrillic')",
    )
    p_audit.add_argument(
        "--fail-on-error",
        action="store_true",
        help="exit with code 1 when any error-severity audit issue is found",
    )
    p_audit.add_argument(
        "--no-save",
        action="store_true",
        help="do not write 09-audit-report.{json,txt,csv} files",
    )
    p_audit.add_argument("--json", action="store_true", help="machine-readable result")
    p_audit.add_argument("--quiet", "-q", action="store_true")
    p_audit.set_defaults(func=cmd_audit)


def cmd_audit(args: argparse.Namespace) -> int:
    """Run CanonArc continuity & localization QA over translated chunks."""
    from book_translator.stages.audit import run_audit
    from book_translator.stages.chunk_glossary.runner import resolve_chunks_dir

    chapters_path = _command_text_dir(args, _command_paths(args))
    chunks_path = (
        resolve_chunks_dir(Path(args.chunks_in).expanduser())
        if args.chunks_in
        else chunks_dir(chapters_path)
    )
    if not has_chunk_files(chunks_path):
        print(
            f"no chunk files in {chunks_path.expanduser().resolve()} — run `chunk` first",
            file=sys.stderr,
        )
        return 2
    trans_path = (
        Path(args.translations_in).expanduser()
        if args.translations_in
        else translations_dir(chunks_path)
    )
    gloss_path = (
        Path(args.glossary_in).expanduser()
        if args.glossary_in
        else glossary_dir(chapters_path)
    )

    try:
        result = run_audit(
            chunks_path,
            translations_path=trans_path,
            glossary_path=gloss_path,
            canonarc_db=args.canonarc_db,
            canonarc_profile=args.canonarc_profile,
            timeline_id=args.canonarc_timeline,
            target_language=args.target_language,
            series_bible=args.series_bible,
            expected_script=args.expected_script,
            save=not args.no_save,
            fail_on_error=args.fail_on_error,
        )
    except (ConfigError, MissingDependencyError, ToolError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        _print_json(result.to_dict())
        return 0 if result.ok else 1

    print(result.summary)
    if result.duplicate_candidates:
        print(f"\nNear-duplicate entity candidates ({len(result.duplicate_candidates)}):")
        for cand in result.duplicate_candidates[:10]:
            print(
                f"  - [{cand['score']:.1f}%] {cand['duplicate_id']} -> "
                f"{cand['canonical_id']}: {cand['reason']}"
            )
    if result.json_report_path:
        print(f"\nreports         : {result.json_report_path}")
        print(f"                  {result.text_report_path}")
        print(f"                  {result.csv_report_path}")
    return 0 if result.ok else 1
