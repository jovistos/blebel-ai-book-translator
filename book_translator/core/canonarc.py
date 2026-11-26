"""CanonArc narrative memory, Series Bible, and continuity QA integration.

All imports of ``canonarc`` live behind lazy helpers here so a minimal install
without ``canonarc`` still imports ``book_translator`` cleanly and raises an
actionable :class:`~book_translator.core.errors.MissingDependencyError` only
when a CanonArc feature is requested.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..documents.layout import book_root
from .constants import (
    CANONARC_BIBLE_JSON_FILENAME,
    CANONARC_DB_FILENAME,
    CANONARC_PROFILES,
    DEFAULT_CANONARC_PROFILE,
    GLOSSARY_CSV_FILENAME,
    GLOSSARY_FILENAME,
    GLOSSARY_MARKDOWN_FILENAME,
)
from .errors import MissingDependencyError, ToolError

_CANONARC_HINT = (
    "CanonArc integration requires the `canonarc` package: "
    "pip install canonarc (or `pip install -e '.[canonarc]'`)"
)

#: Maps legacy book_translator glossary categories onto CanonArc entity kinds.
_CATEGORY_TO_KIND: dict[str, str] = {
    "character": "character",
    "person": "character",
    "place": "location",
    "location": "location",
    "organization": "organization",
    "organisation": "organization",
    "faction": "faction",
    "artifact": "artifact",
    "object": "artifact",
    "item": "artifact",
    "work": "term",
    "terminology": "term",
    "term": "term",
    "concept": "term",
}

#: Default expected writing script for target languages in ScriptConsistencyRule.
_LANGUAGE_SCRIPT_MAP: dict[str, str] = {
    "sr": "latin",
    "sr-latn": "latin",
    "sr-cyrl": "cyrillic",
    "hr": "latin",
    "bs": "latin",
    "sl": "latin",
    "en": "latin",
    "de": "latin",
    "fr": "latin",
    "es": "latin",
    "it": "latin",
    "pt": "latin",
    "pl": "latin",
    "cs": "latin",
    "sk": "latin",
    "ru": "cyrillic",
    "bg": "cyrillic",
    "mk": "cyrillic",
    "uk": "cyrillic",
}


def import_canonarc() -> Any:
    """Import ``canonarc`` lazily with an actionable install hint."""
    try:
        import canonarc
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise MissingDependencyError(_CANONARC_HINT) from exc
    return canonarc


def normalize_canonarc_profile(value: str | None = None) -> str:
    """Validate and normalize a CanonArc profile name."""
    profile = str(value or DEFAULT_CANONARC_PROFILE).strip().lower()
    if profile not in CANONARC_PROFILES:
        raise ToolError(
            f"unknown canonarc profile {value!r}; pick one of {', '.join(CANONARC_PROFILES)}"
        )
    return profile


def canonarc_db_path(anchor: str | Path, explicit: str | Path | None = None) -> Path:
    """Resolve the book's ``canonarc.sqlite`` path from an explicit path or stage folder."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit).expanduser()
    return book_root(anchor) / CANONARC_DB_FILENAME


def expected_script_for_language(target_language: str) -> str | None:
    """Infer the expected writing script (``latin`` / ``cyrillic``) for a target language."""
    code = str(target_language or "").strip().lower().replace("_", "-")
    if code in _LANGUAGE_SCRIPT_MAP:
        return _LANGUAGE_SCRIPT_MAP[code]
    prefix = code.split("-", 1)[0]
    return _LANGUAGE_SCRIPT_MAP.get(prefix)


def build_schema_policy(profile: str) -> Any:
    """Build a ``canonarc.SchemaPolicy`` for ``lexicon``, ``state``, or ``full``."""
    ca = import_canonarc()
    normalized = normalize_canonarc_profile(profile)
    if normalized == "lexicon":
        return ca.SchemaPolicy.lexicon_only()
    if normalized == "state":
        return ca.SchemaPolicy.state_only()
    if normalized == "full":
        return ca.SchemaPolicy.full()
    raise ToolError("cannot build a SchemaPolicy when canonarc profile is 'off'")


def make_canonarc_client(settings: Any) -> Any:
    """Build a ``canonarc.OpenAICompatibleExtractor`` from resolved ``Settings``."""
    ca = import_canonarc()
    model = str(getattr(settings, "model", "") or "").strip() or None
    base_url = str(getattr(settings, "base_url", "") or "https://api.openai.com/v1").strip()
    api_key = getattr(settings, "api_key", None)
    temperature = float(getattr(settings, "temperature", 0.0) or 0.0)
    timeout = float(getattr(settings, "timeout", 120.0) or 120.0)
    max_retries = int(getattr(settings, "max_retries", 2) or 2)
    return ca.OpenAICompatibleExtractor(
        model=model,
        api_key=str(api_key) if api_key else None,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max(1, max_retries),
    )


def make_canonarc_engine(
    db_path: str | Path,
    *,
    profile: str = "lexicon",
    settings: Any = None,
    cache_dir: str | Path | None = None,
    extractor: Any = None,
    embedder: Any = None,
    entity_grouping: str = "cast_and_glossary",
    timeline_id: str | None = None,
) -> Any:
    """Construct a configured ``CanonArcEngine`` with ``TranslationPreset``."""
    ca = import_canonarc()
    normalized = normalize_canonarc_profile(profile)
    policy = build_schema_policy(normalized)
    preset = ca.TranslationPreset(
        policy=policy,
        entity_grouping=entity_grouping,
        include_background_edges=(normalized == "full"),
    )

    resolved_extractor = extractor
    if resolved_extractor is None and settings is not None and normalized in ("state", "full"):
        resolved_extractor = make_canonarc_client(settings)
    if resolved_extractor is not None and cache_dir is not None:
        resolved_extractor = ca.CachedDeltaExtractor(
            resolved_extractor, cache_dir=str(Path(cache_dir).expanduser())
        )

    resolved_embedder = embedder if embedder is not None else ca.OfflineNgramEmbedder()

    db_str = str(db_path)
    if db_str != ":memory:":
        Path(db_str).expanduser().parent.mkdir(parents=True, exist_ok=True)
        db_str = str(Path(db_str).expanduser())

    engine = ca.CanonArcEngine(
        db_str,
        preset=preset,
        extractor=resolved_extractor,
        embedder=resolved_embedder,
        ignore_patterns=ca.COMMON_MARKUP_PATTERNS,
    )

    if timeline_id and timeline_id.strip() and timeline_id.strip() != "main":
        tl = timeline_id.strip()
        existing = {info.timeline_id for info in engine.list_timelines()}
        if tl not in existing:
            engine.branch(at_step=0, name=tl)
        engine.checkout(tl)

    return engine


def build_translation_audit_rules(
    target_language: str,
    *,
    expected_script: str | None = None,
    include_omission_guard: bool = True,
    include_untranslated_source: bool = True,
) -> list[Any]:
    """Build the deterministic localization QA rule stack for ``audit_draft`` / ``audit_timeline``."""
    ca = import_canonarc()
    rules: list[Any] = list(ca.default_audit_rules())

    script = expected_script or expected_script_for_language(target_language)
    if script:
        rules.append(ca.ScriptConsistencyRule(expected_script=script))

    rules.append(ca.PlaceholderPreservationRule())
    if include_untranslated_source:
        rules.append(ca.UntranslatedSourceRule())
    if include_omission_guard:
        rules.append(ca.OmissionGuardRule())
    return rules


def _slugify_id(kind: str, name: str) -> str:
    prefix = {
        "character": "char",
        "location": "loc",
        "organization": "org",
        "faction": "fac",
        "artifact": "art",
        "term": "term",
    }.get(kind.lower(), "ent")
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return f"{prefix}_{slug or 'entity'}"


def _detect_csv_column_map(csv_path: Path) -> dict[str, str] | None:
    """Map legacy ``book_translator`` glossary.csv headers onto CanonArc columns."""
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
    except OSError:
        return None
    if not header:
        return None
    lower_cols = {col.strip().lower(): col.strip() for col in header if col and col.strip()}
    # Native CanonArc CSV already uses canonical_name / entity_id
    if "canonical_name" in lower_cols or "entity_id" in lower_cols:
        return None
    mapping: dict[str, str] = {}
    if "term" in lower_cols:
        mapping[lower_cols["term"]] = "canonical_name"
    if "translation" in lower_cols:
        mapping[lower_cols["translation"]] = "target_name"
    if "category" in lower_cols:
        mapping[lower_cols["category"]] = "kind"
    return mapping or None


def _ingest_legacy_glossary_json(
    engine: Any,
    json_path: Path,
    *,
    target_language: str,
    step: int = 0,
) -> int:
    """Seed Step 0 entities from a legacy ``glossary.json`` if not already present."""
    ca = import_canonarc()
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    raw_entries = payload.get("entries") if isinstance(payload, dict) else payload
    if not isinstance(raw_entries, list):
        return 0

    existing = engine.store.get_all_active_entities(engine.active_timeline, step + 1)
    existing_by_name = {ent.canonical_name.strip().lower(): ent.entity_id for ent in existing}
    existing_ids = {ent.entity_id for ent in existing}

    added = 0
    for item in raw_entries:
        if not isinstance(item, dict):
            continue
        term = " ".join(str(item.get("term") or "").split())
        translation = " ".join(str(item.get("translation") or "").split())
        if not term or not translation:
            continue
        if term.lower() in existing_by_name:
            continue
        raw_cat = str(item.get("category") or "terminology").strip().lower()
        kind = _CATEGORY_TO_KIND.get(raw_cat, "term")
        base_id = _slugify_id(kind, term)
        eid = base_id
        suffix = 2
        while eid in existing_ids:
            eid = f"{base_id}_{suffix}"
            suffix += 1
        attrs: dict[str, Any] = {
            "target_name": translation,
            "target_lang": str(target_language).strip().lower(),
        }
        for key in ("gender", "declension", "notes"):
            val = item.get(key)
            if isinstance(val, str) and val.strip():
                attrs[key] = val.strip()
        raw_aliases = item.get("aliases")
        aliases = (
            [str(a).strip() for a in raw_aliases if isinstance(a, str) and a.strip()]
            if isinstance(raw_aliases, list)
            else []
        )
        engine.register_entity(
            ca.EntityRecord(
                entity_id=eid,
                canonical_name=term,
                kind=kind,
                base_attributes=attrs,
            ),
            aliases=aliases,
            step=step,
        )
        existing_ids.add(eid)
        existing_by_name[term.lower()] = eid
        added += 1
    return added


def sync_bible_into_engine(
    engine: Any,
    glossary_path_or_dir: str | Path | None,
    *,
    target_language: str = "sr",
    series_bible: str | Path | None = None,
    inflection_generator: Any = None,
    step: int = 0,
) -> dict[str, Any]:
    """Sync optional series bible and book glossary (CSV / bible.json / legacy glossary.json) into Step 0."""
    summary: dict[str, Any] = {"series_synced": False, "source": None, "legacy_added": 0}

    if series_bible is not None and str(series_bible).strip():
        series_path = Path(series_bible).expanduser()
        if series_path.is_file():
            col_map = (
                _detect_csv_column_map(series_path)
                if series_path.suffix.lower() == ".csv"
                else None
            )
            if inflection_generator is not None:
                engine.inflection_generator = inflection_generator
            engine.sync_bible_if_changed(
                series_path,
                step=step,
                mode="upsert",
                target_lang=target_language,
                column_map=col_map,
            )
            summary["series_synced"] = True

    if glossary_path_or_dir is None or not str(glossary_path_or_dir).strip():
        return summary

    candidate = Path(glossary_path_or_dir).expanduser()
    glossary_dir = candidate if candidate.is_dir() else candidate.parent

    bible_json = glossary_dir / CANONARC_BIBLE_JSON_FILENAME
    glossary_csv = glossary_dir / GLOSSARY_CSV_FILENAME
    legacy_json = (
        candidate
        if candidate.is_file() and candidate.name == GLOSSARY_FILENAME
        else glossary_dir / GLOSSARY_FILENAME
    )

    if inflection_generator is not None:
        engine.inflection_generator = inflection_generator

    if bible_json.is_file():
        report = engine.sync_bible_if_changed(
            bible_json,
            step=step,
            mode="upsert",
            target_lang=target_language,
        )
        summary["source"] = str(bible_json)
        summary["sync_report"] = report.summary() if hasattr(report, "summary") else ""

    if glossary_csv.is_file():
        col_map = _detect_csv_column_map(glossary_csv)
        report = engine.sync_bible_if_changed(
            glossary_csv,
            step=step,
            mode="upsert",
            target_lang=target_language,
            column_map=col_map,
        )
        summary["source"] = str(glossary_csv)
        summary["sync_report"] = report.summary() if hasattr(report, "summary") else ""
    elif not bible_json.is_file() and legacy_json.is_file():
        added = _ingest_legacy_glossary_json(
            engine,
            legacy_json,
            target_language=target_language,
            step=step,
        )
        summary["source"] = str(legacy_json)
        summary["legacy_added"] = added

    return summary


def bootstrap_book_bible(
    engine: Any,
    sections: Sequence[Any],
    *,
    source_language: str,
    target_language: str,
    book_title: str = "",
    cache_dir: str | Path | None = None,
    export_dir: str | Path | None = None,
    instructions: str = "",
    client: Any = None,
    inflection_generator: Any = None,
    step: int = 0,
) -> Any:
    """Run ``engine.bootstrap_bible(...)`` and export JSON / CSV / Markdown Series Bible artifacts."""
    out_dir = Path(export_dir).expanduser() if export_dir is not None else None
    export_json_path: Path | None = None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        export_json_path = out_dir / CANONARC_BIBLE_JSON_FILENAME

    editorial = instructions.strip()
    if book_title.strip():
        prefix = f"Book title: {book_title.strip()}."
        editorial = f"{prefix} {editorial}".strip()

    kwargs: dict[str, Any] = {
        "source_lang": source_language,
        "target_lang": target_language,
        "instructions": editorial,
        "step": step,
    }
    if client is not None:
        kwargs["client"] = client
    if inflection_generator is not None:
        kwargs["inflection_generator"] = inflection_generator
    if cache_dir is not None:
        kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
    if export_json_path is not None:
        kwargs["export_path"] = str(export_json_path)

    boot = engine.bootstrap_bible(sections, **kwargs)

    if out_dir is not None:
        engine.export_bible(
            out_dir / CANONARC_BIBLE_JSON_FILENAME,
            at_step=step,
        )
        engine.export_bible(
            out_dir / GLOSSARY_CSV_FILENAME,
            at_step=step,
            include_provenance=True,
            excel_bom=True,
        )
        engine.export_bible(
            out_dir / GLOSSARY_MARKDOWN_FILENAME,
            at_step=step,
            include_state=False,
            include_provenance=True,
        )

    return boot


def canonarc_entities_to_glossary_entries(
    engine: Any,
    *,
    at_step: int = 0,
) -> list[dict[str, Any]]:
    """Export CanonArc Step 0 entities into ``book_translator``'s legacy ``glossary.json`` row format."""
    entities = engine.store.get_all_active_entities(engine.active_timeline, at_step + 1)
    all_aliases = engine.store.get_all_active_aliases(engine.active_timeline, at_step + 1)
    aliases_by_entity: dict[str, list[str]] = {}
    for al in all_aliases:
        if getattr(al, "kind", "") != "inflection" and getattr(al, "alias", "").strip():
            aliases_by_entity.setdefault(al.entity_id, []).append(al.alias.strip())

    rows: list[dict[str, Any]] = []
    for ent in entities:
        target_name = str(ent.base_attributes.get("target_name") or "").strip()
        if not target_name:
            continue
        row: dict[str, Any] = {
            "entity_id": ent.entity_id,
            "term": ent.canonical_name,
            "translation": target_name,
            "category": ent.kind or "term",
            "chapter_index": 0,
            "chapter_filename": "",
            "repeats": [],
        }
        for attr in ("gender", "declension", "notes"):
            val = ent.base_attributes.get(attr)
            if isinstance(val, str) and val.strip():
                row[attr] = val.strip()
        ent_aliases = aliases_by_entity.get(ent.entity_id, [])
        if ent_aliases:
            row["aliases"] = ent_aliases
        rows.append(row)
    return rows


__all__ = [
    "bootstrap_book_bible",
    "build_schema_policy",
    "build_translation_audit_rules",
    "canonarc_db_path",
    "canonarc_entities_to_glossary_entries",
    "expected_script_for_language",
    "import_canonarc",
    "make_canonarc_client",
    "make_canonarc_engine",
    "normalize_canonarc_profile",
    "sync_bible_into_engine",
]
