"""Stage 4: build the book-wide CanonArc Series Bible and glossary exports.

Step 1 (:mod:`book_translator.stages.dictionary`) reduces every chapter to its
entity-bearing first mentions. This package bootstraps the book's CanonArc
Series Bible (``canonarc.sqlite``, ``bible.json``, ``glossary.csv``,
``glossary.json``, ``glossary.md``) from those reduced sentences.
"""

from .runner import (
    ChapterGlossary,
    ChapterPlan,
    ChapterStartHook,
    GlossaryResult,
    GlossaryTerm,
    ProgressHook,
    chapter_kind,
    resolve_sentences_dir,
    run_glossary,
    select_chapters,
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
