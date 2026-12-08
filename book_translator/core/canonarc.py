"""CanonArc narrative memory, Series Bible, and continuity QA integration.

CanonArc 0.3 replaced the mutable ``CanonArcEngine`` facade with an immutable
:class:`canonarc.engine.World` composition root plus timeline-bound
:class:`canonarc.engine.Timeline` handles.  This module is the single adapter
between that API and BleBel's pipeline:

* :func:`make_canonarc_engine` builds a :class:`CanonArcRuntime` (a thin wrapper
  around ``World`` + ``Timeline``) and configures the localization policy,
  embedder, extractor, and translation prompt adapter.
* :class:`CanonArcStep` wraps ``Timeline.step()`` and exposes the transactional
  operations the translation loop needs (pre-commit auditing, extraction, and
  Voice Bank harvesting) while delegating all reads/writes to CanonArc.
* The Series Bible helpers (``bootstrap_book_bible``, ``sync_bible_into_engine``)
  now operate on a ``Timeline`` instead of reaching into engine internals.

All imports of ``canonarc`` stay behind lazy helpers so a minimal install still
imports ``book_translator`` cleanly and raises an actionable
:class:`~book_translator.core.errors.MissingDependencyError` only when a
CanonArc feature is requested.
"""

from __future__ import annotations

import csv
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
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
    "CanonArc integration requires the `canonarc` package (0.3.0): "
    "pip install canonarc==0.3.0"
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
    """Build a ``canonarc.WorldPolicy`` for ``lexicon``, ``state``, or ``full``.

    CanonArc 0.3 renamed ``SchemaPolicy`` to ``WorldPolicy`` and split the voice
    ranking knobs into ``VoicePolicy``.  The tier profile itself is unchanged and
    is still exposed through ``policy.graph.has_tier(...)``.
    """
    ca = import_canonarc()
    normalized = normalize_canonarc_profile(profile)
    if normalized == "lexicon":
        return ca.WorldPolicy.lexicon_only()
    if normalized == "state":
        return ca.WorldPolicy.state_only()
    if normalized == "full":
        return ca.WorldPolicy.full()
    raise ToolError("cannot build a WorldPolicy when canonarc profile is 'off'")


def make_canonarc_client(settings: Any) -> Any:
    """Build a ``canonarc.OpenAICompatibleExtractor`` from resolved ``Settings``."""
    from canonarc.extractors import OpenAICompatibleExtractor

    model = str(getattr(settings, "model", "") or "").strip() or None
    base_url = str(getattr(settings, "base_url", "") or "https://api.openai.com/v1").strip()
    api_key = getattr(settings, "api_key", None)
    temperature = float(getattr(settings, "temperature", 0.0) or 0.0)
    timeout = float(getattr(settings, "timeout", 120.0) or 120.0)
    max_retries = int(getattr(settings, "max_retries", 2) or 2)
    return OpenAICompatibleExtractor(
        model=model,
        api_key=str(api_key) if api_key else None,
        base_url=base_url,
        temperature=temperature,
        timeout=timeout,
        max_retries=max(1, max_retries),
    )


class CanonArcStep:
    """Timeline step wrapper exposing the transactional operations BleBel needs.

    CanonArc 0.3 keeps ``StepTransaction`` deliberately small (retrieval, staging,
    and an atomic commit).  Pre-commit auditing, LLM extraction, voice harvesting,
    and trace collection moved into ``canonarc.workflows.StepRunner``.  This
    wrapper composes those primitives so the translation loop can continue to
    audit a draft, translate, extract, harvest, and commit in one transaction.
    """

    def __init__(
        self,
        runtime: CanonArcRuntime,
        timeline: Any,
        tx: Any,
        *,
        lang: str | None = None,
        source_text: str = "",
        prev_text: str = "",
        next_text: str = "",
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.runtime = runtime
        self.timeline = timeline
        self.tx = tx
        self.step = int(tx.step)
        self.lang = lang
        self.source_text = source_text
        self.prev_text = prev_text
        self.next_text = next_text
        self.content_hash = content_hash
        self.checkpoint_metadata = dict(checkpoint_metadata or {})
        self.adapter = runtime.adapter
        self.extractor = runtime.extractor
        self._started_perf: float | None = None
        self._audit_traces: list[Any] = []
        self._staged_delta: Any = None
        self._raw_delta: Any = None
        self._extraction_skipped_by_policy = False
        self._voice_candidates_extracted = 0
        self._voice_gate1_rejected = 0
        self._voice_gate2_rejected = 0
        self._voice_harvested_count = 0
        self._voice_harvested_ids: list[str] = []

    # -- context manager --------------------------------------------------- #
    def __enter__(self) -> CanonArcStep:
        self._started_perf = time.perf_counter()
        self.tx.__enter__()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.tx.__exit__(exc_type, exc_val, exc_tb)

    @property
    def context(self) -> Any:
        return self.tx.context

    @property
    def status(self) -> str:
        return str(self.tx.status)

    # -- mutation staging -------------------------------------------------- #
    def commit(
        self,
        delta: Any = None,
        exemplars: Sequence[Any] = (),
        episodes: Sequence[Any] = (),
        *,
        bypass_gate: bool = False,
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Stage mutations for the atomic commit performed when the step exits."""
        if content_hash is not None:
            self.content_hash = content_hash
        if delta is not None:
            self.tx.stage_delta(delta)
            self._staged_delta = delta
        if exemplars:
            self.tx.stage_exemplars(exemplars, bypass_gate=bypass_gate)
        if episodes:
            self.tx.stage_episodes(episodes)
        if delta is None and not exemplars and not episodes:
            # An empty step still has to record a checkpoint so causal resume can
            # reuse it (image-only / empty chunks take this path).
            self.tx.set_checkpoint(
                content_hash=content_hash,
                metadata=checkpoint_metadata,
            )

    def extract_and_commit(
        self,
        scene_text: str,
        *,
        extractor: Any = None,
        exemplars: Sequence[Any] = (),
        episodes: Sequence[Any] = (),
        bypass_gate: bool = False,
        prev_text: str | None = None,
        next_text: str | None = None,
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        **_: Any,
    ) -> Any:
        """Run the configured extractor, normalize the delta, and stage it."""
        from canonarc.models import StepDelta

        if not self.timeline.policy.graph.has_tier(3):
            self._extraction_skipped_by_policy = True
            empty = StepDelta()
            self._raw_delta = empty
            self.commit(
                exemplars=exemplars,
                episodes=episodes,
                bypass_gate=bypass_gate,
                content_hash=content_hash,
                checkpoint_metadata=checkpoint_metadata,
            )
            return empty
        active_extractor = extractor or self.extractor
        if active_extractor is None:
            raise ValueError("No DeltaExtractor provided to CanonArcRuntime.")
        runner = self.runner(active_extractor)
        outcome = runner.extract_delta(
            self.context,
            scene_text,
            prev_text=self.prev_text if prev_text is None else prev_text,
            next_text=self.next_text if next_text is None else next_text,
        )
        self._raw_delta = outcome.raw_delta
        self.commit(
            outcome.normalized_delta,
            exemplars=exemplars,
            episodes=episodes,
            bypass_gate=bypass_gate,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
        )
        return outcome.normalized_delta

    def runner(self, extractor: Any) -> Any:
        from canonarc.workflows import StepRunner

        return StepRunner(
            self.timeline,
            adapter=self.adapter,
            extractor=extractor,
        )

    def harvest_voice(
        self,
        text: str,
        *,
        source_text: str = "",
        lang: str | None = None,
        prev_text: str | None = None,
        next_text: str | None = None,
        stage: bool = True,
        **_: Any,
    ) -> list[Any]:
        """Run Gate-1/Gate-2 voice harvesting and stage passing exemplars."""
        if not self.timeline.policy.graph.has_tier(5) or not text.strip():
            return []
        effective_lang = self.lang if lang is None else lang
        effective_prev = self.prev_text if prev_text is None else prev_text
        effective_next = self.next_text if next_text is None else next_text
        harvest = self.timeline.voice.harvest(
            text,
            step=self.step,
            context=self.context,
            source_text=source_text or self.source_text,
            lang=effective_lang,
            prev_text=effective_prev,
            next_text=effective_next,
            staged_delta=self._staged_delta,
        )
        self._voice_candidates_extracted += harvest.candidates_extracted
        self._voice_gate1_rejected += harvest.gate1_rejected
        self._voice_gate2_rejected += harvest.gate2_rejected
        if harvest.exemplars:
            if stage:
                self.tx.stage_exemplars(
                    harvest.exemplars,
                    bypass_gate=harvest.requires_bypass_gate,
                )
            self._voice_harvested_count += len(harvest.exemplars)
            self._voice_harvested_ids.extend(
                ex.exemplar_id for ex in harvest.exemplars if ex.exemplar_id
            )
        return list(harvest.exemplars)

    def audit_draft(
        self,
        target_text: str,
        *,
        source_text: str | None = None,
        rules: Sequence[Any] | None = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Audit a pre-commit draft using CanonArc's deterministic QA rules."""
        from canonarc.audit import run_audit_draft
        from canonarc.workflows import DraftAuditTrace

        report = run_audit_draft(
            self.timeline,
            self.step,
            source_text=self.source_text if source_text is None else source_text,
            target_text=target_text,
            context=self.context,
            rules=rules,
            lang=kwargs.pop("lang", None) or self.lang,
            **kwargs,
        )
        self._audit_traces.append(
            DraftAuditTrace(
                attempt=len(self._audit_traces) + 1,
                label=label,
                passed=bool(report.passed),
                error_count=int(report.error_count),
                warning_count=int(report.warning_count),
                info_count=int(report.info_count),
                report=report,
            )
        )
        return report

    # -- provenance -------------------------------------------------------- #
    def to_trace_dict(
        self,
        *,
        include_raw_delta: bool = False,
        exclude_none: bool = True,
    ) -> dict[str, Any]:
        """Serialize the step provenance (audits, staged delta, voice stats)."""
        from canonarc.workflows import (
            StepTrace,
            TransactionUsageSummary,
            VoiceHarvestTrace,
        )

        staged = self._staged_delta
        delta_counts = {
            "entities": len(staged.entities) if staged is not None else 0,
            "edges": len(staged.edges) if staged is not None else 0,
            "episodes": len(staged.episodes) if staged is not None else 0,
            "epistemic_updates": (
                len(staged.epistemic_updates) if staged is not None else 0
            ),
        }
        duration_ms = (
            round((time.perf_counter() - self._started_perf) * 1000.0, 3)
            if self._started_perf is not None
            else None
        )
        result = self.tx.result
        trace = StepTrace(
            timeline_id=self.timeline.timeline_id,
            step=self.step,
            lang=self.lang,
            rerun_clean=bool(getattr(self.tx, "rerun_clean", True)),
            status=self.tx.status,
            content_hash=self.content_hash,
            checkpoint_metadata=self.checkpoint_metadata,
            duration_ms=duration_ms,
            context=self.context.to_summary(),
            audit_reports=list(self._audit_traces),
            extraction_skipped_by_policy=self._extraction_skipped_by_policy,
            raw_delta=(
                self._raw_delta
                if include_raw_delta and self._raw_delta is not None
                else None
            ),
            staged_delta=staged,
            delta_counts=delta_counts,
            voice_harvest=VoiceHarvestTrace(
                candidates_extracted=self._voice_candidates_extracted,
                gate1_rejected=self._voice_gate1_rejected,
                gate2_rejected=self._voice_gate2_rejected,
                staged_count=self._voice_harvested_count,
                staged_exemplar_ids=list(self._voice_harvested_ids),
            ),
            harvested_voice_count=self._voice_harvested_count,
            committed_episode_ids=(
                [ep.episode_id for ep in result.episodes] if result is not None else []
            ),
            indexed_exemplar_ids=(
                [ex.exemplar_id for ex in result.exemplars] if result is not None else []
            ),
            error=self.tx.error,
            usage=TransactionUsageSummary(),
        )
        return trace.model_dump(mode="json", exclude_none=exclude_none)


@dataclass
class CanonArcRuntime:
    """Thin adapter over a CanonArc 0.3 ``World`` and one bound ``Timeline``."""

    world: Any
    timeline: Any
    profile: str
    adapter: Any
    extractor: Any = None
    entity_grouping: str = "cast_and_glossary"
    cache_dir: Path | None = None

    @property
    def store(self) -> Any:
        return self.world.store

    @property
    def active_timeline(self) -> str:
        return str(self.timeline.timeline_id)

    def timeline_for(self, timeline_id: str | None = None) -> Any:
        if timeline_id is None or timeline_id == self.timeline.timeline_id:
            return self.timeline
        return self.world.timeline(timeline_id)

    def list_timelines(self) -> list[Any]:
        return list(self.world.list_timelines())

    def with_inflection_generator(self, generator: Any) -> CanonArcRuntime:
        """Return a runtime sharing the same store with an inflection plugin installed."""
        if generator is None or generator is self.world.inflection_generator:
            return self
        world = self.world.with_plugins(inflection_generator=generator)
        return CanonArcRuntime(
            world=world,
            timeline=world.timeline(self.timeline.timeline_id),
            profile=self.profile,
            adapter=self.adapter,
            extractor=self.extractor,
            entity_grouping=self.entity_grouping,
            cache_dir=self.cache_dir,
        )

    # -- translation step -------------------------------------------------- #
    def step_transaction(
        self,
        step: int,
        *,
        text: str = "",
        mentions: Sequence[str] = (),
        top_k_voice: int | None = None,
        top_k_episodes: int | None = None,
        pov_entity_ids: Sequence[str] | None = None,
        pov_mode: str = "any",
        edge_types: Sequence[str] | None = None,
        location_id: str | None = None,
        rerun_clean: bool = True,
        prev_text: str = "",
        next_text: str = "",
        lang: str | None = None,
        content_hash: str | None = None,
        checkpoint_metadata: dict[str, Any] | None = None,
        timeline_id: str | None = None,
        **_: Any,
    ) -> CanonArcStep:
        """Open a CanonArc step transaction bound to a ``Timeline``."""
        from canonarc.engine import POVSpec, RetrievalQuery

        timeline = self.timeline_for(timeline_id)
        pov = (
            POVSpec(
                entity_ids=tuple(pov_entity_ids),
                mode="all" if str(pov_mode).lower() == "all" else "any",
            )
            if pov_entity_ids
            else None
        )
        query = RetrievalQuery(
            text=text,
            prev_text=prev_text,
            mentions=tuple(mentions),
            pov=pov,
            top_k_voice=top_k_voice,
            top_k_episodes=top_k_episodes,
            edge_types=tuple(edge_types) if edge_types is not None else None,
            location_id=location_id,
            lang=lang,
        )
        tx = timeline.step(
            step,
            query,
            rerun_clean=rerun_clean,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
        )
        return CanonArcStep(
            self,
            timeline,
            tx,
            lang=lang,
            source_text=text,
            prev_text=prev_text,
            next_text=next_text,
            content_hash=content_hash,
            checkpoint_metadata=checkpoint_metadata,
        )

    def format_context(self, ctx: Any) -> str:
        """Render a ``StepContext`` through the configured translation adapter."""
        return str(self.adapter.render(ctx))

    def plan_resume(
        self,
        step_hashes: Sequence[tuple[int, str]],
        *,
        timeline_id: str | None = None,
        apply_rollback: bool = True,
        **kwargs: Any,
    ) -> Any:
        timeline = self.timeline_for(timeline_id)
        return timeline.checkpoints.plan_resume(
            step_hashes,
            apply_rollback=apply_rollback,
            **kwargs,
        )

    def audit_timeline(
        self,
        *,
        timeline_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        from canonarc.audit import run_audit_timeline

        return run_audit_timeline(self.timeline_for(timeline_id), **kwargs)

    def find_duplicate_candidates(
        self,
        *,
        timeline_id: str | None = None,
        **kwargs: Any,
    ) -> list[Any]:
        from canonarc.audit import find_duplicate_candidates

        return find_duplicate_candidates(self.timeline_for(timeline_id), **kwargs)

    def consolidate_chapter(
        self,
        *,
        chapter_id: str,
        start_step: int,
        end_step: int,
        timeline_id: str | None = None,
    ) -> list[Any]:
        """Best-effort chapter episode consolidation at the end of a chapter."""
        timeline = self.timeline_for(timeline_id)
        return list(
            timeline.episodes.consolidate_chapter(
                step=max(start_step, end_step),
                chapter_id=chapter_id,
                before_step=end_step + 1,
            )
        )

    def close(self) -> None:
        self.world.close()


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
) -> CanonArcRuntime:
    """Construct a configured :class:`CanonArcRuntime` with a translation preset."""
    from canonarc.embedders import OfflineNgramEmbedder
    from canonarc.engine import World, WorldPlugins
    from canonarc.extractors import CachedDeltaExtractor
    from canonarc.policy import TextPolicy
    from canonarc.presets import TranslationAdapter
    from canonarc.text_masking import COMMON_MARKUP_PATTERNS

    normalized = normalize_canonarc_profile(profile)
    policy = build_schema_policy(normalized)
    ignore_patterns = tuple(
        pattern.pattern if hasattr(pattern, "pattern") else str(pattern)
        for pattern in COMMON_MARKUP_PATTERNS
    )
    policy = replace(policy, text=TextPolicy(ignore_patterns=ignore_patterns))

    resolved_extractor = extractor
    if resolved_extractor is None and settings is not None and normalized in ("state", "full"):
        resolved_extractor = make_canonarc_client(settings)
    resolved_cache_dir = (
        Path(cache_dir).expanduser() if cache_dir is not None else None
    )
    if resolved_extractor is not None and resolved_cache_dir is not None:
        resolved_extractor = CachedDeltaExtractor(
            resolved_extractor, cache_dir=str(resolved_cache_dir)
        )

    resolved_embedder = embedder if embedder is not None else OfflineNgramEmbedder()

    db_str = str(db_path)
    if db_str != ":memory:":
        db_str = str(Path(db_str).expanduser())
        Path(db_str).parent.mkdir(parents=True, exist_ok=True)

    world = World(
        db_str,
        policy=policy,
        plugins=WorldPlugins(embedder=resolved_embedder),
    )

    requested_timeline = str(timeline_id or "main").strip() or "main"
    existing = {info.timeline_id for info in world.list_timelines()}
    if requested_timeline not in existing:
        world.branch("main", at_step=0, name=requested_timeline)
    timeline = world.timeline(requested_timeline)

    adapter = TranslationAdapter(
        lexicon_only=(normalized == "lexicon"),
        include_background_edges=(normalized == "full"),
        entity_grouping=entity_grouping,  # type: ignore[arg-type]
    )
    return CanonArcRuntime(
        world=world,
        timeline=timeline,
        profile=normalized,
        adapter=adapter,
        extractor=resolved_extractor,
        entity_grouping=entity_grouping,
        cache_dir=resolved_cache_dir,
    )


def build_translation_audit_rules(
    target_language: str,
    *,
    expected_script: str | None = None,
    include_omission_guard: bool = True,
    include_untranslated_source: bool = True,
) -> list[Any]:
    """Build the deterministic localization QA rule stack for ``audit_draft`` / ``audit_timeline``."""
    from canonarc.audit import (
        OmissionGuardRule,
        PlaceholderPreservationRule,
        ScriptConsistencyRule,
        UntranslatedSourceRule,
        default_audit_rules,
    )

    rules: list[Any] = list(default_audit_rules())

    script = expected_script or expected_script_for_language(target_language)
    if script:
        rules.append(ScriptConsistencyRule(expected_script=script))

    rules.append(PlaceholderPreservationRule())
    if include_untranslated_source:
        rules.append(UntranslatedSourceRule())
    if include_omission_guard:
        rules.append(OmissionGuardRule())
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
    runtime: CanonArcRuntime,
    json_path: Path,
    *,
    target_language: str,
    step: int = 0,
) -> int:
    """Seed Step 0 entities from a legacy ``glossary.json`` if not already present."""
    from canonarc.models import EntityInput

    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    raw_entries = payload.get("entries") if isinstance(payload, dict) else payload
    if not isinstance(raw_entries, list):
        return 0

    cutoff = step + 1
    existing = runtime.store.graph.get_all_entities(runtime.active_timeline, cutoff)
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
        runtime.timeline.entities.register(
            EntityInput(
                entity_id=eid,
                canonical_name=term,
                kind=kind,
                base_attributes=attrs,
            ),
            aliases=aliases,
            step=step,
            target_lang=target_language,
            auto_inflect=False,
        )
        existing_ids.add(eid)
        existing_by_name[term.lower()] = eid
        added += 1
    return added


def sync_bible_into_engine(
    engine: CanonArcRuntime,
    glossary_path_or_dir: str | Path | None,
    *,
    target_language: str = "sr",
    series_bible: str | Path | None = None,
    inflection_generator: Any = None,
    step: int = 0,
) -> dict[str, Any]:
    """Sync optional series bible and book glossary (CSV / bible.json / legacy glossary.json) into Step 0."""
    from canonarc.bible import sync_bible_if_changed

    summary: dict[str, Any] = {"series_synced": False, "source": None, "legacy_added": 0}
    runtime = engine.with_inflection_generator(inflection_generator)

    if series_bible is not None and str(series_bible).strip():
        series_path = Path(series_bible).expanduser()
        if series_path.is_file():
            col_map = (
                _detect_csv_column_map(series_path)
                if series_path.suffix.lower() == ".csv"
                else None
            )
            sync_bible_if_changed(
                runtime.timeline,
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

    if bible_json.is_file():
        report = sync_bible_if_changed(
            runtime.timeline,
            bible_json,
            step=step,
            mode="upsert",
            target_lang=target_language,
        )
        summary["source"] = str(bible_json)
        summary["sync_report"] = report.summary() if hasattr(report, "summary") else ""

    if glossary_csv.is_file():
        col_map = _detect_csv_column_map(glossary_csv)
        report = sync_bible_if_changed(
            runtime.timeline,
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
            runtime,
            legacy_json,
            target_language=target_language,
            step=step,
        )
        summary["source"] = str(legacy_json)
        summary["legacy_added"] = added

    return summary


def bootstrap_book_bible(
    engine: CanonArcRuntime,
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
    """Run ``canonarc.bootstrap_bible`` and export JSON / CSV / Markdown Series Bible artifacts."""
    from canonarc.bible import bootstrap_bible, export_bible

    runtime = engine.with_inflection_generator(inflection_generator)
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
    if cache_dir is not None:
        kwargs["cache_dir"] = str(Path(cache_dir).expanduser())
    if export_json_path is not None:
        kwargs["export_path"] = str(export_json_path)

    boot = bootstrap_bible(runtime.timeline, sections, **kwargs)

    if out_dir is not None:
        export_bible(
            runtime.timeline,
            out_dir / CANONARC_BIBLE_JSON_FILENAME,
            format="json",
            at_step=step,
        )
        export_bible(
            runtime.timeline,
            out_dir / GLOSSARY_CSV_FILENAME,
            format="csv",
            at_step=step,
            include_provenance=True,
            excel_bom=True,
        )
        export_bible(
            runtime.timeline,
            out_dir / GLOSSARY_MARKDOWN_FILENAME,
            format="md",
            at_step=step,
            include_state=False,
            include_provenance=True,
        )

    return boot


def canonarc_entities_to_glossary_entries(
    engine: CanonArcRuntime,
    *,
    at_step: int = 0,
) -> list[dict[str, Any]]:
    """Export CanonArc Step 0 entities into ``book_translator``'s legacy ``glossary.json`` row format."""
    cutoff = at_step + 1
    entities = engine.store.graph.get_all_entities(engine.active_timeline, cutoff)
    all_aliases = engine.store.graph.get_all_aliases(engine.active_timeline, cutoff)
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
    "CanonArcRuntime",
    "CanonArcStep",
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
