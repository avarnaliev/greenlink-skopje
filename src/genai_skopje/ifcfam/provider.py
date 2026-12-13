"""The IFC family provider (K11, 1.12.2026): recognises questions backed by an IFC model (and an optional
modelling-requirements workbook), parses the model and workbook, and serves deterministic facts by kind."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.ifcfam.book import Book, read_book
from genai_skopje.ifcfam.entities import Mentions, Rules, extract_mentions, read_rules
from genai_skopje.ifcfam.facts import _STANDARD_CATEGORY
from genai_skopje.ifcfam.menu import KINDS, facts_of_kind, gather_all_facts, sure_kinds_of
from genai_skopje.ifcfam.model import IfcModel
from genai_skopje.ifcfam.step import StepError, parse_step
from genai_skopje.locators import Entity, Header, LocatorError, SheetRow, format_locator
from genai_skopje.readers import ReadError
from genai_skopje.retrieval.guides import Guide

NOTES = (
    "The source is an IFC building model (with an optional modelling-requirements workbook). "
    "All areas, distances, elevations, and counts are computed from the model geometry and properties. "
    "Keep geometric areas distinct from recorded text area labels, keep room counts distinct from dwelling counts, "
    "and do not treat modelling requirements or example values as measured building data."
)

# Small in-process cache keyed by (path, size, mtime_ns) so repeated questions on the same IFC/XLSX parse once.
_MODEL_CACHE: dict[tuple[str, int, int], IfcModel] = {}
_BOOK_CACHE: dict[tuple[str, int, int], Book] = {}
_MAX_CACHE = 4


def _cache_key(path: Path) -> tuple[str, int, int]:
    st = path.stat()
    return str(path.resolve()), st.st_size, st.st_mtime_ns


# What may go wrong while a file is read and built into a model: the answer is "unreadable", never an exception.
_READ_ERRORS = (StepError, ValueError, IndexError, KeyError, TypeError, AttributeError, UnicodeError, OSError)


def _load_model(path: Path, settings: RunSettings) -> IfcModel:
    key = _cache_key(path)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        step = parse_step(text, path.name, settings.readers.max_ifc_entities, settings.readers.max_ifc_token_chars)
        model = IfcModel(step, settings.answering.ifc_max_space_faces,
                         settings.answering.ifc_max_space_work, settings.answering.ifc_max_model_work)
    except _READ_ERRORS as error:
        raise NotRecognized("ifc_unreadable") from error
    if len(_MODEL_CACHE) >= _MAX_CACHE:
        _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = model
    return model


def _load_book(path: Path, settings: RunSettings, name: str) -> Book:
    key = _cache_key(path)
    if key in _BOOK_CACHE:
        return _BOOK_CACHE[key]
    if len(_BOOK_CACHE) >= _MAX_CACHE:
        _BOOK_CACHE.clear()
    book = read_book(path, settings.readers, name)
    _BOOK_CACHE[key] = book
    return book


def _workbook_terms(model: IfcModel, book: Book | None) -> tuple[str, ...]:
    if book is None:
        return ()
    names = [name for _, name in model.property_names]
    terms: list[str] = []
    for req in book.requirements(names):
        terms.append(req.name)
        for _, value in req.fields:
            if len(value) <= 40:
                terms.append(value)
    return tuple(dict.fromkeys(terms))


class _Recognized:
    # The facts of a part are put in the order of the words they share with the part (the family was built and
    # measured so, before the reranking became a choice of the provider).
    rerank_by_words = True

    def __init__(self, model: IfcModel, ifc_source: Source, book: Book | None, book_source: Source | None,
                 found: Mentions, rules: Rules, terms: tuple[str, ...], question: Question,
                 settings: RunSettings, notes: str = NOTES) -> None:
        self.model = model
        self.ifc_source = ifc_source
        self.book = book
        self.book_source = book_source
        self.found = found
        self.rules = rules
        self.terms = terms
        self.question = question
        self.settings = settings
        self.notes = notes

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        return gather_all_facts(self.model, self.book, self.found, self.rules, self.settings.answering,
                                self.question.question, self.settings.answering.family_part_facts, self.terms)

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return sure_kinds_of(self.model, self.book, self.found, self.rules, self.settings.answering, part, self.terms,
                             self.question.question)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        return facts_of_kind(self.model, self.book, self.found, self.rules, self.settings.answering, kind, part,
                             limit, self.terms)

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        try:
            if ref.file == "ifc":
                inner = Header() if ref.row is None else Entity(ref.row)
                return self.ifc_source, format_locator(inner)
            if ref.file == "book" and self.book_source is not None and ref.row is not None and ref.field:
                return self.book_source, format_locator(SheetRow(ref.field, ref.row))
        except LocatorError:
            return None
        return None


class IfcProvider:
    name = "ifc"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_ifc

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        cfg = settings.answering
        ifc_source: Source | None = None
        book_source: Source | None = None
        for sid in question.source_ids:
            src = sources.get(sid)
            if src is None:
                continue
            ext = Path(src.file).suffix.lower()
            if ext == ".ifc" and ifc_source is None:
                ifc_source = src
            elif ext == ".xlsx" and book_source is None:
                book_source = src
        if ifc_source is None:
            return None
        ifc_path = data_dir / ifc_source.file
        if not ifc_path.is_file():
            raise NotRecognized("ifc_missing")
        if ifc_path.stat().st_size > cfg.ifc_max_file_bytes:
            raise NotRecognized("ifc_too_large")
        if ifc_path.stat().st_size == 0:
            raise NotRecognized("ifc_empty")
        model = _load_model(ifc_path, settings)
        if not model.spaces and not model.storeys:
            raise NotRecognized("ifc_empty")

        book: Book | None = None
        notes = NOTES
        if book_source is not None:
            book_path = data_dir / book_source.file
            if book_path.is_file() and book_path.stat().st_size <= cfg.ifc_max_file_bytes:
                try:
                    book = _load_book(book_path, settings, book_source.file)
                except (*_READ_ERRORS, ReadError):
                    notes = f"{NOTES} {cfg.ifc_book_unreadable_note}"

        rules = read_rules(question.context, model, cfg)
        terms = _workbook_terms(model, book)
        found = extract_mentions(question.question, model, terms, rules, cfg, _STANDARD_CATEGORY)
        return _Recognized(model, ifc_source, book, book_source, found, rules, terms, question, settings, notes)
