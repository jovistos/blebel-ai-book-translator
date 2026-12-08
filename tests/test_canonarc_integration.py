"""End-to-end offline tests for the CanonArc integration across Stages 4, 8, Audit, and Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from book_translator.core.canonarc import (
    build_schema_policy,
    build_translation_audit_rules,
    canonarc_db_path,
    expected_script_for_language,
    make_canonarc_engine,
    normalize_canonarc_profile,
    sync_bible_into_engine,
)
from book_translator.core.errors import ToolError
from book_translator.core.llm import TokenUsage
from book_translator.pipeline.options import PhaseSelection, PipelineOptions
from book_translator.pipeline.parser import build_parser as build_pipeline_parser
from book_translator.stages.audit import run_audit
from book_translator.stages.glossary import run_glossary
from book_translator.stages.translation import run_translation
from book_translator.stages.translation.models import ChunkTranslationAnswer
from book_translator.stages.translation.translator import TranslationOutcome
from canonarc.models import EntityDelta, StepDelta


class _FakeBibleClient:
    """Deterministic JsonCompletionClient double for BibleBuilder tests."""

    model = "fake-bible-model"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: int = 0

    def call_json_api(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> tuple[str, dict[str, int]]:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return json.dumps(self._responses[idx], ensure_ascii=False), {
            "prompt_tokens": 50,
            "completion_tokens": 30,
            "total_tokens": 80,
        }


class _ScriptedTranslator:
    """Deterministic ChunkTranslator double that records prompts and returns scripted answers."""

    name = "scripted-translator"
    json_only = False

    def __init__(self, answers: list[str]) -> None:
        self._answers = list(answers)
        self.prompts: list[str] = []

    def translate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        source_text: str = "",
    ) -> TranslationOutcome:
        self.prompts.append(user_prompt)
        idx = min(len(self.prompts) - 1, len(self._answers) - 1)
        text = self._answers[idx]
        return TranslationOutcome(
            answer=ChunkTranslationAnswer(translation=text),
            usage=TokenUsage(input_tokens=40, output_tokens=30, total_tokens=70, calls=1),
            attempts=1,
            method="scripted",
        )


class _ScriptedExtractor:
    """Deterministic DeltaExtractor double that records scene text."""

    model = "scripted-extractor"

    def __init__(self) -> None:
        self.calls: list[str] = []

    def extract_delta(self, system_prompt: str, user_prompt: str, scene_text: str) -> StepDelta:
        self.calls.append(scene_text)
        return StepDelta(
            entities=[
                EntityDelta(
                    entity_id="char_hero",
                    canonical_name="Hero",
                    kind="character",
                    base_attributes={"target_name": "Heroj"},
                )
            ]
        )


def _setup_book_chunks(book_dir: Path, chunks: list[tuple[str, str, str]]) -> Path:
    """Create 05-chunks/ with _chunk_manifest.json for offline translation/audit tests."""
    chunks_dir = book_dir / "05-chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    manifest_chunks: list[dict[str, Any]] = []
    for global_index, (filename, chapter_filename, text) in enumerate(chunks):
        (chunks_dir / filename).write_text(text, encoding="utf-8")
        manifest_chunks.append(
            {
                "global_index": global_index,
                "chunk_index": global_index,
                "filename": filename,
                "chapter_filename": chapter_filename,
                "chapter_index": 1,
                "chars": len(text),
                "tokens": max(1, len(text.split())),
            }
        )
    (chunks_dir / "_chunk_manifest.json").write_text(
        json.dumps(
            {
                "source_file": "mystery.md",
                "chunk_count": len(chunks),
                "chunks": manifest_chunks,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return chunks_dir


# --------------------------------------------------------------------------- #
# Core adapter tests
# --------------------------------------------------------------------------- #
def test_core_canonarc_helpers(tmp_path: Path) -> None:
    assert normalize_canonarc_profile("LEXICON") == "lexicon"
    assert normalize_canonarc_profile(None) == "full"
    with pytest.raises(ToolError):
        normalize_canonarc_profile("invalid_profile")

    assert expected_script_for_language("sr") == "latin"
    assert expected_script_for_language("sr-Cyrl") == "cyrillic"
    assert expected_script_for_language("ru") == "cyrillic"

    book_dir = tmp_path / "my-book"
    chunks_dir = book_dir / "05-chunks"
    chunks_dir.mkdir(parents=True)
    assert canonarc_db_path(chunks_dir) == book_dir / "canonarc.sqlite"

    policy = build_schema_policy("lexicon")
    assert policy.graph.has_tier(1) and policy.graph.has_tier(4) and not policy.graph.has_tier(2)

    rules = build_translation_audit_rules("sr")
    rule_names = {r.name for r in rules}
    assert {"exonym_leak", "target_term_compliance", "script_consistency", "placeholder_preservation"} <= rule_names


def test_sync_legacy_glossary_json_into_engine(tmp_path: Path) -> None:
    glossary_dir = tmp_path / "04-glossary"
    glossary_dir.mkdir()
    (glossary_dir / "glossary.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "term": "Hercule Poirot",
                        "translation": "Erkil Poaro",
                        "category": "character",
                        "gender": "M",
                    },
                    {
                        "term": "London",
                        "translation": "London",
                        "category": "place",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    engine = make_canonarc_engine(tmp_path / "canonarc.sqlite", profile="lexicon")
    try:
        summary = sync_bible_into_engine(engine, glossary_dir, target_language="sr")
        assert summary["legacy_added"] == 2
        entities = engine.store.graph.get_all_entities(engine.active_timeline, 1)
        names = {e.canonical_name: e.base_attributes.get("target_name") for e in entities}
        assert names == {"Hercule Poirot": "Erkil Poaro", "London": "London"}

        # Idempotent second sync adds 0 duplicates
        summary2 = sync_bible_into_engine(engine, glossary_dir, target_language="sr")
        assert summary2["legacy_added"] == 0
    finally:
        engine.close()


# --------------------------------------------------------------------------- #
# Stage 4 (glossary) with CanonArc BibleBuilder
# --------------------------------------------------------------------------- #
def test_stage4_glossary_canonarc_bootstrap_and_series_continuity(tmp_path: Path) -> None:
    book_dir = tmp_path / "book1"
    chapters_dir = book_dir / "02-chapters"
    unique_dir = book_dir / "04-reduced-unique"
    glossary_dir = book_dir / "04-glossary"
    chapters_dir.mkdir(parents=True)
    unique_dir.mkdir(parents=True)

    (chapters_dir / "01-chapter-1.md").write_text(
        "# Chapter 1\n\nHercule Poirot arrived in Brussels.\n", encoding="utf-8"
    )
    (unique_dir / "01-chapter-1.md").write_text(
        "Hercule Poirot arrived in Brussels.\n", encoding="utf-8"
    )

    fake_client = _FakeBibleClient(
        [
            {
                "entities": [
                    {
                        "canonical_name": "Hercule Poirot",
                        "kind": "character",
                        "target_name": "Erkil Poaro",
                        "gender": "M",
                        "aliases": ["Poirot", "the little Belgian"],
                        "notes": "Belgian detective",
                    }
                ],
                "alias_updates": [],
            }
        ]
    )

    result = run_glossary(
        str(chapters_dir),
        str(glossary_dir),
        sentences_dir=str(unique_dir),
        source_language="en",
        target_language="sr",
        canonarc_profile="lexicon",
        canonarc_client=fake_client,
    )
    assert result.ok
    assert result.extractor == "canonarc:BibleBuilder"
    assert result.entry_count == 1
    assert (book_dir / "canonarc.sqlite").is_file()
    assert (glossary_dir / "bible.json").is_file()
    assert (glossary_dir / "glossary.csv").is_file()
    assert (glossary_dir / "glossary.md").is_file()
    assert (glossary_dir / "glossary.json").is_file()

    # Book 2 inherits Book 1's Series Bible via series_bible=...
    book2_dir = tmp_path / "book2"
    ch2 = book2_dir / "02-chapters"
    u2 = book2_dir / "04-reduced-unique"
    g2 = book2_dir / "04-glossary"
    ch2.mkdir(parents=True)
    u2.mkdir(parents=True)
    (ch2 / "01-chapter-1.md").write_text(
        "# Chapter 1\n\nHercule Poirot met Captain Hastings.\n", encoding="utf-8"
    )
    (u2 / "01-chapter-1.md").write_text(
        "Hercule Poirot met Captain Hastings.\n", encoding="utf-8"
    )
    fake_client2 = _FakeBibleClient(
        [
            {
                "entities": [
                    {
                        "canonical_name": "Captain Hastings",
                        "kind": "character",
                        "target_name": "Kapetan Hejstings",
                        "gender": "M",
                    }
                ],
                "alias_updates": [],
            }
        ]
    )
    res2 = run_glossary(
        str(ch2),
        str(g2),
        sentences_dir=str(u2),
        source_language="en",
        target_language="sr",
        canonarc_profile="lexicon",
        series_bible=str(glossary_dir / "bible.json"),
        canonarc_client=fake_client2,
    )
    assert res2.ok
    terms2 = {row["term"]: row["translation"] for row in res2.entries}
    assert terms2["Hercule Poirot"] == "Erkil Poaro"
    assert terms2["Captain Hastings"] == "Kapetan Hejstings"


# --------------------------------------------------------------------------- #
# Stage 8 (translation): bypasses Stage 6, runs audit_draft auto-repair, causal resume
# --------------------------------------------------------------------------- #
def test_stage8_translation_canonarc_bypasses_stage6_and_repairs_exonym_leak(
    tmp_path: Path,
) -> None:
    book_dir = tmp_path / "novel"
    chunks_dir = _setup_book_chunks(
        book_dir,
        [
            (
                "00000-01-chapter-1-0000.md",
                "01-chapter-1.md",
                "Hercule Poirot stepped off the train in Brussels.",
            ),
            (
                "00001-01-chapter-1-0001.md",
                "01-chapter-1.md",
                "Hercule Poirot smiled quietly and adjusted his mustache.",
            ),
        ],
    )
    glossary_dir = book_dir / "04-glossary"
    glossary_dir.mkdir()
    (glossary_dir / "glossary.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "term": "Hercule Poirot",
                        "translation": "Erkil Poaro",
                        "category": "character",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # Note: 06-chunk-glossary/ intentionally does NOT exist!

    # Chunk 1 attempt 1 leaks untranslated "Hercule Poirot"; repair attempt fixes it to "Erkil Poaro".
    # Chunk 2 succeeds on attempt 1.
    translator = _ScriptedTranslator(
        [
            "Hercule Poirot je sišao sa voza u Briselu.",
            "Erkil Poaro je sišao sa voza u Briselu.",
            "Erkil Poaro se tiho osmehnuo i popravio brkove.",
        ]
    )

    result = run_translation(
        str(chunks_dir),
        str(book_dir / "08-translations"),
        glossary_path=str(glossary_dir),
        source_language="en",
        target_language="sr",
        translator=translator,
        canonarc_profile="lexicon",
    )
    assert result.ok
    assert result.glossary_scope == "canonarc"
    assert result.ok_count == 2
    # 3 total translator calls: chunk 1 initial + chunk 1 audit repair + chunk 2 initial
    assert len(translator.prompts) == 3
    assert "Erkil Poaro" in translator.prompts[0]
    assert "Audit repair instructions" in translator.prompts[1]

    translated_1 = (book_dir / "08-translations" / "00000-01-chapter-1-0000.md").read_text(
        encoding="utf-8"
    )
    assert "Erkil Poaro" in translated_1
    assert "Hercule Poirot" not in translated_1

    # Debug prompt JSON contains CanonArc provenance trace
    debug_json = json.loads(
        (book_dir / "08-translation-prompts" / "00000-01-chapter-1-0000.md.json").read_text(
            encoding="utf-8"
        )
    )
    assert "canonarc" in debug_json
    assert len(debug_json["canonarc"]["audit_reports"]) == 2
    assert debug_json["canonarc"]["audit_reports"][0]["passed"] is False
    assert debug_json["canonarc"]["audit_reports"][1]["passed"] is True

    # Causal resume: re-running unchanged chunks reuses both without calling translator
    translator_resume = _ScriptedTranslator(["SHOULD NOT BE CALLED"])
    resumed = run_translation(
        str(chunks_dir),
        str(book_dir / "08-translations"),
        glossary_path=str(glossary_dir),
        source_language="en",
        target_language="sr",
        translator=translator_resume,
        canonarc_profile="lexicon",
        resume=True,
    )
    assert resumed.ok
    assert resumed.reused_count == 2
    assert len(translator_resume.prompts) == 0


# --------------------------------------------------------------------------- #
# Post-translation Audit stage
# --------------------------------------------------------------------------- #
def test_stage_audit_detects_exonym_and_script_drift(tmp_path: Path) -> None:
    book_dir = tmp_path / "audited_book"
    chunks_dir = _setup_book_chunks(
        book_dir,
        [
            (
                "00000-01-chapter-1-0000.md",
                "01-chapter-1.md",
                "Hercule Poirot entered the silent library.",
            ),
        ],
    )
    glossary_dir = book_dir / "04-glossary"
    glossary_dir.mkdir()
    (glossary_dir / "glossary.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "term": "Hercule Poirot",
                        "translation": "Erkil Poaro",
                        "category": "character",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    trans_dir = book_dir / "08-translations"
    trans_dir.mkdir()
    # Deliberately leak untranslated name AND Cyrillic script word
    (trans_dir / "00000-01-chapter-1-0000.md").write_text(
        "Hercule Poirot je ušao u tihu библиотеку.", encoding="utf-8"
    )

    audit = run_audit(
        chunks_dir,
        translations_path=trans_dir,
        glossary_path=glossary_dir,
        target_language="sr",
        fail_on_error=True,
    )
    assert not audit.passed
    assert not audit.ok
    assert audit.error_count >= 2
    codes = {issue["code"] for issue in audit.issues}
    assert "exonym_leak" in codes
    assert "script_drift" in codes
    assert Path(audit.json_report_path).is_file()
    assert Path(audit.text_report_path).is_file()
    assert Path(audit.csv_report_path).is_file()


# --------------------------------------------------------------------------- #
# Pipeline phase selection with CanonArc
# --------------------------------------------------------------------------- #
def test_pipeline_options_defaults_to_canonarc() -> None:
    parser = build_pipeline_parser()
    ns = parser.parse_args(["--with-translate", "--canonarc-profile", "lexicon"])
    selection = PhaseSelection.from_namespace(ns)
    assert selection.translate is True
    assert selection.glossary is True

    opts = PipelineOptions.from_namespace(ns)
    assert opts.stage.canonarc_profile == "lexicon"
    assert opts.stage.glossary_scope == "canonarc"

    ns_default = parser.parse_args(["--with-translate"])
    opts_default = PipelineOptions.from_namespace(ns_default)
    assert opts_default.stage.canonarc_profile == "full"
    assert opts_default.stage.glossary_scope == "canonarc"


def test_wizard_synthesizes_canonarc_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from book_translator.cli.commands import wizard as wizard_mod

    book = tmp_path / "novel.md"
    book.write_text("# Chapter 1\n\nHello.\n", encoding="utf-8")
    bible = tmp_path / "book1" / "04-glossary" / "bible.json"
    bible.parent.mkdir(parents=True)
    bible.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(wizard_mod.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("book_translator.paths.default_output_dir", lambda: tmp_path)

    # Interactive answers:
    # preset=1 (Full), provider=1 (toml), src="", dst="", canonarc=2 (state),
    # series_bible=1 (book1 bible.json), audit="y", first_chapters="",
    # checkpoints="n", skip="y", cpu="n", action="p" (print command and exit)
    answers = iter(["1", "1", "", "", "2", "1", "y", "", "n", "y", "n", "p"])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))

    rc = wizard_mod.main([str(book)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--canonarc-profile state" in out
    assert f"--series-bible {bible}" in out
    assert "--no-canonarc-audit" not in out


def test_pipeline_translate_runs_without_chunk_glossary_when_canonarc_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CanonArc skips stage 6, so stage 8 must NOT skip for missing 06-chunk-glossary."""
    from book_translator.pipeline.driver import PipelineDriver
    from book_translator.stages import translation as translation_stage

    book = tmp_path / "novel.md"
    book.write_text("# Chapter 1\n\nHercule Poirot arrived.\n", encoding="utf-8")
    out_root = tmp_path / "out"
    book_dir = out_root / "novel"
    _setup_book_chunks(
        book_dir,
        [("00000-01-chapter-1-0000.md", "01-chapter-1.md", "Hercule Poirot arrived.")],
    )
    glossary_dir = book_dir / "04-glossary"
    glossary_dir.mkdir(parents=True, exist_ok=True)
    (glossary_dir / "glossary.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "source": "Hercule Poirot",
                        "target": "Herkul Poaro",
                        "kind": "character",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    # Crucially, 06-chunk-glossary does NOT exist.
    assert not (book_dir / "06-chunk-glossary").exists()

    called: dict[str, Any] = {}
    real_run_translation = translation_stage.run_translation

    def fake_run_translation(*args: Any, **kwargs: Any) -> Any:
        called["glossary_scope"] = kwargs.get("glossary_scope")
        called["canonarc_profile"] = kwargs.get("canonarc_profile")
        kwargs["translator"] = _ScriptedTranslator(["Herkul Poaro je stigao."])
        kwargs["settings"] = None
        kwargs["settings_factory"] = None
        return real_run_translation(*args, **kwargs)

    monkeypatch.setattr(translation_stage, "run_translation", fake_run_translation)

    parser = build_pipeline_parser()
    ns = parser.parse_args(
        [
            str(book),
            "--output-root",
            str(out_root),
            "--start-at",
            "translate",
            "--stop-after",
            "translate",
            "--with-translate",
            "--canonarc-profile",
            "lexicon",
            "--no-log",
        ]
    )
    driver = PipelineDriver(PipelineOptions.from_namespace(ns))
    rc = driver.run()
    out = capsys.readouterr().out

    assert rc == 0
    assert called == {"glossary_scope": "canonarc", "canonarc_profile": "lexicon"}
    assert "no per-chunk glossary" not in out
    assert "glossary canonarc" in out
    assert (book_dir / "08-translations" / "00000-01-chapter-1-0000.md").read_text(
        encoding="utf-8"
    ) == "Herkul Poaro je stigao."


def test_stage8_full_profile_extracts_state_and_writes_provenance_trace(
    tmp_path: Path,
) -> None:
    """The ``full`` profile must extract a StepDelta, commit it, and record provenance."""
    book_dir = tmp_path / "novel"
    chunks_dir = _setup_book_chunks(
        book_dir,
        [
            (
                "00000-01-chapter-1-0000.md",
                "01-chapter-1.md",
                "Hero arrived at the gate.",
            ),
            (
                "00001-02-chapter-2-0000.md",
                "02-chapter-2.md",
                "Hero crossed the courtyard.",
            ),
        ],
    )
    glossary_dir = book_dir / "04-glossary"
    glossary_dir.mkdir()
    (glossary_dir / "glossary.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "term": "Hero",
                        "translation": "Heroj",
                        "category": "character",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    translator = _ScriptedTranslator(
        ["Heroj je stigao do kapije.", "Heroj je prešao dvorište."]
    )
    extractor = _ScriptedExtractor()
    engine = make_canonarc_engine(
        book_dir / "canonarc.sqlite", profile="full", extractor=extractor
    )
    try:
        result = run_translation(
            str(chunks_dir),
            str(book_dir / "08-translations"),
            glossary_path=str(glossary_dir),
            source_language="en",
            target_language="sr",
            translator=translator,
            canonarc_profile="full",
            canonarc_engine=engine,
        )
        assert result.ok
        assert result.ok_count == 2
        entities = engine.store.graph.get_all_entities("main", 10)
        assert any(e.entity_id == "char_hero" for e in entities)
    finally:
        engine.close()

    debug_json = json.loads(
        (book_dir / "08-translation-prompts" / "00000-01-chapter-1-0000.md.json").read_text(
            encoding="utf-8"
        )
    )
    trace = debug_json["canonarc"]
    assert trace["status"] == "committed"
    assert trace["delta_counts"]["entities"] == 1
    assert trace["audit_reports"][0]["passed"] is True
    assert trace["voice_harvest"]["candidates_extracted"] >= 0
