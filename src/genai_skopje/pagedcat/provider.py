"""Paged CityJSON building catalog provider (`pagedcat`) for the families skeleton."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import LocatorError, Pointer, format_locator
from genai_skopje.pagedcat.entities import Params, extract_params
from genai_skopje.pagedcat.kinds import KINDS, facts_of, sure_kinds
from genai_skopje.pagedcat.load import Catalog, load_catalog
from genai_skopje.retrieval.guides import Guide

NOTES = (
    "The files are paged CityJSON building catalogs. Vertex coordinates are decoded via each file's "
    "transform, and areas and volumes are computed in verified projected metres. Null attributes are "
    "reported separately from zero. Every figure in the facts is computed by the program; copy numbers, "
    "ids, and attribute names exactly as written."
)


class _Recognized:
    rerank_by_words = False

    def __init__(self, catalog: Catalog, question: Question, settings: RunSettings) -> None:
        self.catalog = catalog
        self.question = question
        self.settings = settings
        self.notes = NOTES
        cfg = settings.answering
        self.parts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations) or [question.question]
        self._params: dict[str, Params] = {}
        self._sure: dict[str, list[str]] = {}
        for part in self.parts:
            p = extract_params(catalog, question.question, question.context, part, cfg.pagedcat_default_decimals)
            self._params[part] = p
            self._sure[part] = sure_kinds(catalog, part, p, cfg)

    def _params_for(self, part: str) -> Params:
        if part not in self._params:
            cfg = self.settings.answering
            self._params[part] = extract_params(self.catalog, self.question.question, self.question.context,
                                                part, cfg.pagedcat_default_decimals)
        return self._params[part]

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        if part not in self._sure:
            p = self._params_for(part)
            self._sure[part] = sure_kinds(self.catalog, part, p, self.settings.answering)
        own = self._sure[part]
        if own or part not in self.parts:
            return list(own)
        # Follow-up part without own cues inherits the nearest earlier part's kind
        idx = self.parts.index(part)
        for earlier in reversed(self.parts[:idx]):
            if self._sure.get(earlier):
                return list(self._sure[earlier])
        return []

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        p = self._params_for(part)
        return facts_of(kind, self.catalog, part, p, self.settings.answering, limit)

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        cfg = self.settings.answering
        out: list[Fact] = []
        seen: set[str] = set()
        for part in self.parts:
            for item in part_facts(self, part, self.sure_kinds(part), ask, cfg):
                key = item.sentence or f"{item.name}:{item.value}"
                if key not in seen:
                    seen.add(key)
                    out.append(item)
        return out

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.catalog.by_source.get(ref.file)
        if source is None:
            return None
        tokens = tuple(tok for tok in ref.field.split("/") if tok) if ref.field else ()
        try:
            return source, format_locator(Pointer(tokens))
        except LocatorError:
            return None


class PagedcatProvider:
    name = "pagedcat"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_pagedcat

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        cfg = settings.answering
        try:
            catalog = load_catalog(
                question, sources, data_dir,
                max_file_bytes=cfg.pagedcat_max_file_bytes,
                max_features=cfg.pagedcat_max_features,
                max_vertices=cfg.pagedcat_max_vertices,
                skip_ids=frozenset(guide.source_id for guide in guides),
            )
            recognized = _Recognized(catalog, question, settings)
            # Rule 3: accept ONLY when every part has at least one computed fact from a sure kind.
            for idx, part in enumerate(recognized.parts):
                sk = recognized.sure_kinds(part)
                if not sk:
                    raise NotRecognized(f"pagedcat_part_{idx + 1}_no_sure_kind")
                has_fact = any(recognized.facts_for(k, part, None, 1) for k in sk)  # type: ignore[arg-type]
                if not has_fact:
                    raise NotRecognized(f"pagedcat_part_{idx + 1}_no_fact")
            return recognized
        except NotRecognized:
            raise
        except (ValueError, OverflowError, RecursionError, TypeError, OSError) as exc:
            raise NotRecognized("pagedcat_unreadable") from exc
