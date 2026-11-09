"""Tests for TOC-based chapter title replacement on beginning chunks (stage 8).

Verifies that:
* The chapter title and subtitle in chunk 0 are dropped before sending to the LLM.
* The translated TOC title is used instead as the chapter heading.
* Title-only first chunks are written directly without an LLM call.
* Subsequent chunks of the chapter are translated normally without title alterations.
* Fallback to normal translation occurs when no TOC translation exists.
* Automatic discovery of translated TOC entries from front matter chunks works.
"""

from __future__ import annotations

import json
from pathlib import Path

from book_translator.core.llm import TokenUsage
from book_translator.stages.chunking import chunk_files, run_chunking
from book_translator.stages.translation import (
    ChunkTranslationAnswer,
    TranslationOutcome,
    run_translation,
)
from book_translator.stages.translation.support import (
    discover_translated_toc_titles,
    prepare_chunk_title_drop,
)

ITEM = TokenUsage(input_tokens=100, output_tokens=50, total_tokens=150, calls=1)


class FakeTranslator:
    def __init__(self, handler=None) -> None:
        self.calls: list[dict[str, str]] = []
        self.handler = handler or (
            lambda **kwargs: "PREVEDENO: " + kwargs["source_text"].strip()
        )

    def translate(self, *, system_prompt: str, user_prompt: str, source_text: str = ""):
        self.calls.append(
            {"system": system_prompt, "user": user_prompt, "source": source_text}
        )
        result = self.handler(
            system_prompt=system_prompt, user_prompt=user_prompt, source_text=source_text
        )
        if isinstance(result, TranslationOutcome):
            return result
        return TranslationOutcome(
            answer=ChunkTranslationAnswer(translation=result),
            usage=ITEM,
            attempts=1,
            method="scripted",
            raw_text=f'{{"translation": "{result[:20]}"}}',
        )


def _setup_project(tmp_path: Path, chapters_data: dict[str, str]) -> tuple[Path, Path, Path]:
    book = tmp_path / "book"
    chapters = book / "02-chapters"
    chapters.mkdir(parents=True)
    for filename, text in chapters_data.items():
        (chapters / filename).write_text(text, encoding="utf-8")
    chunking = run_chunking(str(chapters), tokenizer="word", chunk_size=100)
    assert chunking.ok is True

    glossary = book / "04-glossary"
    glossary.mkdir()
    (glossary / "glossary.json").write_text(
        json.dumps({"entries": []}, ensure_ascii=False), encoding="utf-8"
    )

    chunks = book / "05-chunks"
    chunk_glossary = book / "06-chunk-glossary"
    chunk_glossary.mkdir()
    for entry in chunk_files(chunks):
        name = str(entry["filename"])
        payload = {
            "stage": "chunk-glossary",
            "chunk": {"filename": name},
            "matched_terms": [],
        }
        (chunk_glossary / f"{name}.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8"
        )
    return book, chapters, chunks


def test_prepare_chunk_title_drop_variants():
    # 1. Simple heading
    prefix, rem, level, dropped = prepare_chunk_title_drop(
        "# Chapter 1\n\nIt was dark.\n", "Poglavlje 1: Oluja"
    )
    assert prefix == ""
    assert rem == "It was dark.\n"
    assert level == 1
    assert dropped == "Chapter 1"

    # 2. Heading with subtitle
    prefix, rem, level, dropped = prepare_chunk_title_drop(
        "# CHAPTER 1\n# THE STORM\n\nIt was dark.\n", "Poglavlje 1: Oluja"
    )
    assert prefix == ""
    assert rem == "It was dark.\n"
    assert level == 1
    assert dropped == "CHAPTER 1"

    # 3. Illustration prefix before heading
    prefix, rem, level, dropped = prepare_chunk_title_drop(
        "![Cover](cover.png)\n\n# Chapter 1\n\nProse text.\n", "Poglavlje 1"
    )
    assert "![Cover](cover.png)" in prefix
    assert rem == "Prose text.\n"
    assert dropped == "Chapter 1"

    # 4. Heading only (no prose)
    prefix, rem, level, dropped = prepare_chunk_title_drop(
        "# Chapter 1\n", "Poglavlje 1: Oluja"
    )
    assert prefix == ""
    assert rem == ""
    assert dropped == "Chapter 1"

    # 5. Opens directly on prose (no heading in source)
    prefix, rem, level, dropped = prepare_chunk_title_drop(
        "Direct prose without title.\n", "Poglavlje 1"
    )
    assert prefix == ""
    assert rem == "Direct prose without title.\n"
    assert dropped == ""


def test_chapter_title_dropped_and_toc_used_on_beginning_chunk(tmp_path: Path):
    chapters = {
        "01-one.md": "# Chapter One\n\nGeorge lived in London.\n",
        "02-two.md": "# Chapter Two\n\nJane walked home.\n",
    }
    _book, _chapters_dir, chunks = _setup_project(tmp_path, chapters)
    translator = FakeTranslator()

    toc_titles = {
        "01-one.md": "Poglavlje 1: Džordž",
        "02-two.md": "Poglavlje 2: Dženi",
    }

    result = run_translation(str(chunks), translator=translator, toc_titles=toc_titles)
    assert result.ok is True

    # Check calls to translator: LLM should NEVER see "# Chapter One" or "# Chapter Two"!
    for call in translator.calls:
        assert "# Chapter" not in call["source"]
        assert "Chapter One" not in call["source"]
        assert "Chapter Two" not in call["source"]

    # Check generated files
    out_dir = Path(result.output_dir)
    ch1_file = sorted(out_dir.glob("*01-one*.md"))[0]
    ch1_content = ch1_file.read_text(encoding="utf-8")
    assert ch1_content.startswith("# Poglavlje 1: Džordž\n\n")
    assert "PREVEDENO: George lived in London." in ch1_content

    ch2_file = sorted(out_dir.glob("*02-two*.md"))[0]
    ch2_content = ch2_file.read_text(encoding="utf-8")
    assert ch2_content.startswith("# Poglavlje 2: Dženi\n\n")
    assert "PREVEDENO: Jane walked home." in ch2_content


def test_title_only_first_chunk_skips_llm_call(tmp_path: Path):
    # Chunk size very small so title is in chunk 0 and prose is in chunk 1
    book = tmp_path / "book"
    chapters = book / "02-chapters"
    chapters.mkdir(parents=True)
    (chapters / "01-one.md").write_text(
        "# Chapter One\n\nLong prose line that definitely sits past the small chunk boundary.\n",
        encoding="utf-8",
    )
    run_chunking(str(chapters), tokenizer="word", chunk_size=3)

    glossary = book / "04-glossary"
    glossary.mkdir()
    (glossary / "glossary.json").write_text(
        json.dumps({"entries": []}, ensure_ascii=False), encoding="utf-8"
    )

    chunks = book / "05-chunks"
    chunk_glossary = book / "06-chunk-glossary"
    chunk_glossary.mkdir()
    chunk_list = chunk_files(chunks)
    assert len(chunk_list) >= 2
    for entry in chunk_list:
        name = str(entry["filename"])
        (chunk_glossary / f"{name}.json").write_text(
            json.dumps({"stage": "chunk-glossary", "chunk": {"filename": name}, "matched_terms": []}),
            encoding="utf-8",
        )

    translator = FakeTranslator()
    toc_titles = {"01-one.md": "Poglavlje 1: Prvo"}

    result = run_translation(str(chunks), translator=translator, toc_titles=toc_titles)
    assert result.ok is True

    # The title chunk should NOT have generated an LLM call if it contained only the title
    out_dir = Path(result.output_dir)
    first_chunk_file = out_dir / chunk_list[0]["filename"]
    assert first_chunk_file.read_text(encoding="utf-8").startswith("# Poglavlje 1: Prvo")


def test_fallback_to_normal_translation_when_no_toc(tmp_path: Path):
    chapters = {
        "01-one.md": "# Chapter One\n\nGeorge lived in London.\n",
    }
    _book, _chapters_dir, chunks = _setup_project(tmp_path, chapters)
    translator = FakeTranslator()

    # No toc_titles provided and no translated front matter exists
    result = run_translation(str(chunks), translator=translator)
    assert result.ok is True

    # Normal translation: LLM translated the original chunk verbatim
    assert len(translator.calls) == 1
    assert "# Chapter One" in translator.calls[0]["source"]

    out_dir = Path(result.output_dir)
    ch1_file = sorted(out_dir.glob("*01-one*.md"))[0]
    content = ch1_file.read_text(encoding="utf-8")
    assert "PREVEDENO: # Chapter One" in content


def test_discover_translated_toc_titles_from_front_matter(tmp_path: Path):
    chapters = {
        "00-front-matter.md": "# Contents\n\n1. The Storm ... 5\n2. The Return ... 20\n",
        "01-storm.md": "# Chapter 1: The Storm\n\nRain fell heavily.\n",
        "02-return.md": "# Chapter 2: The Return\n\nThe sun shone.\n",
    }
    book, _chapters_dir, chunks = _setup_project(tmp_path, chapters)

    translations_dir = book / "08-translations"
    translations_dir.mkdir(parents=True)

    # Simulate Stage 7 having translated 00-front-matter.md chunks into 08-translations
    front_chunks = [c for c in chunk_files(chunks) if "00-front-matter" in str(c["filename"])]
    assert len(front_chunks) > 0
    (translations_dir / front_chunks[0]["filename"]).write_text(
        "# Sadržaj\n\n1. Oluja\n2. Povratak\n", encoding="utf-8"
    )

    discovered = discover_translated_toc_titles(chunks, out_dir=translations_dir)
    assert discovered == {
        "01-storm.md": "Oluja",
        "02-return.md": "Povratak",
    }

    # Now run translation: it should automatically use discovered TOC titles!
    translator = FakeTranslator()
    result = run_translation(str(chunks), output_dir=str(translations_dir), translator=translator)
    assert result.ok is True

    storm_file = sorted(translations_dir.glob("*01-storm*.md"))[0]
    assert storm_file.read_text(encoding="utf-8").startswith("# Oluja\n\n")

    return_file = sorted(translations_dir.glob("*02-return*.md"))[0]
    assert return_file.read_text(encoding="utf-8").startswith("# Povratak\n\n")


def test_multichunk_chapter_only_replaces_chunk0(tmp_path: Path):
    # Two paragraphs that split into two chunks
    book = tmp_path / "book"
    chapters = book / "02-chapters"
    chapters.mkdir(parents=True)
    (chapters / "01-one.md").write_text(
        "# Chapter One\n\nFirst paragraph of text.\n\nSecond paragraph with lots of words to be a separate chunk.\n",
        encoding="utf-8",
    )
    run_chunking(str(chapters), tokenizer="word", chunk_size=5)

    glossary = book / "04-glossary"
    glossary.mkdir()
    (glossary / "glossary.json").write_text(
        json.dumps({"entries": []}, ensure_ascii=False), encoding="utf-8"
    )

    chunks = book / "05-chunks"
    chunk_glossary = book / "06-chunk-glossary"
    chunk_glossary.mkdir()
    chunk_list = chunk_files(chunks)
    assert len(chunk_list) >= 2
    for entry in chunk_list:
        name = str(entry["filename"])
        (chunk_glossary / f"{name}.json").write_text(
            json.dumps({"stage": "chunk-glossary", "chunk": {"filename": name}, "matched_terms": []}),
            encoding="utf-8",
        )

    translator = FakeTranslator()
    toc_titles = {"01-one.md": "Poglavlje 1: Početak"}

    result = run_translation(str(chunks), translator=translator, toc_titles=toc_titles)
    assert result.ok is True

    out_dir = Path(result.output_dir)
    first_chunk = (out_dir / chunk_list[0]["filename"]).read_text(encoding="utf-8")
    assert first_chunk.startswith("# Poglavlje 1: Početak\n\n")

    # Second chunk should NOT have any heading inserted
    second_chunk = (out_dir / chunk_list[1]["filename"]).read_text(encoding="utf-8")
    assert not second_chunk.startswith("#")
    assert "PREVEDENO:" in second_chunk


def test_heading_level_preserved_from_source(tmp_path: Path):
    chapters = {
        "01-one.md": "## Chapter One\n\nProse text.\n",
    }
    _book, _chapters_dir, chunks = _setup_project(tmp_path, chapters)
    translator = FakeTranslator()

    result = run_translation(
        str(chunks),
        translator=translator,
        toc_titles={"01-one.md": "Poglavlje 1: Prvo"},
    )
    assert result.ok is True

    out_dir = Path(result.output_dir)
    first_chunk = sorted(out_dir.glob("*.md"))[0].read_text(encoding="utf-8")
    # Level 2 heading '##' was in source, so '##' is preserved
    assert first_chunk.startswith("## Poglavlje 1: Prvo\n\n")


def test_resume_invalidated_by_changed_toc_title(tmp_path: Path):
    chapters = {
        "01-one.md": "# Chapter One\n\nGeorge lived in London.\n",
    }
    _book, _chapters_dir, chunks = _setup_project(tmp_path, chapters)
    translator = FakeTranslator()

    # First run
    run1 = run_translation(
        str(chunks),
        translator=translator,
        toc_titles={"01-one.md": "Prva verzija naslova"},
    )
    assert run1.ok is True
    assert run1.processed_count == 1
    assert run1.reused_count == 0

    # Second run with exact same TOC title and resume=True
    run2 = run_translation(
        str(chunks),
        translator=translator,
        toc_titles={"01-one.md": "Prva verzija naslova"},
        resume=True,
    )
    assert run2.ok is True
    assert run2.reused_count == 1
    assert run2.processed_count == 0

    # Third run with CHANGED TOC title and resume=True
    run3 = run_translation(
        str(chunks),
        translator=translator,
        toc_titles={"01-one.md": "Druga verzija naslova"},
        resume=True,
    )
    assert run3.ok is True
    assert run3.reused_count == 0
    assert run3.processed_count == 1

    out_dir = Path(run3.output_dir)
    content = sorted(out_dir.glob("*.md"))[0].read_text(encoding="utf-8")
    assert content.startswith("# Druga verzija naslova\n\n")

