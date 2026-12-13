"""The tree-register family (K02, 1.12.2026, experiment): the provider of the generic fact sheet (families/) for a
question whose files are point layers of trees (GeoJSON, GML, GeoPackage) with an XSD of the fields. It reads the
layers, finds what the question mentions, picks the kinds of facts of each part, computes them, and says where each
fact comes from (a record by its key, a line of a text file, or a file as a whole)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import FamilyAsk, Kind, NotRecognized
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.locators import Key, Line, LocatorError, Pointer, format_locator
from genai_skopje.retrieval.guides import Guide
from genai_skopje.trees.entities import Mentions, extract
from genai_skopje.trees.facts import KEY, LINE, Ctx
from genai_skopje.trees.kinds import FUNCTIONS
from genai_skopje.trees.load import Lexicon, Register, RegisterError, load_lexicon, load_register
from genai_skopje.trees.menu import KINDS, sure_kinds

NOTES = ("The files are point layers of a tree register; the GeoJSON, GML and GeoPackage files of a layer are the same "
         "records. A null is not zero and an empty value is not a null. Figures in the facts are already computed and "
         "rounded; copy them.")
# The registers read last, by the data folder and the ids and SHA256 of the question's sources: the questions of one
# extract share their files, so they are read once (the facts never change a register).
_CACHE: dict[tuple, Register] = {}
_CACHE_SIZE = 4


class _Recognized:
    def __init__(self, register: Register, mentions: Mentions, question: Question, lexicon: Lexicon) -> None:
        self.register, self.mentions, self.question, self.lexicon = register, mentions, question, lexicon
        self.notes = NOTES
        self.ctx = Ctx(register, mentions, lexicon, question.question)
        self._crown_ids = len(self.ctx.ids_with("crown_diameter")) if register.roles.get("crown_diameter") else 0

    def facts(self, ask: FamilyAsk) -> list[Fact]:
        found: list[Fact] = []
        for kind in sure_kinds(self.question.question, self.question.question, self.mentions, self.register,
                               self.lexicon, self._crown_ids):
            found.extend(FUNCTIONS[kind](self.ctx, self.question.question))
        return found

    def kinds(self) -> Sequence[Kind]:
        return KINDS

    def sure_kinds(self, part: str) -> list[str]:
        return sure_kinds(part, self.question.question, self.mentions, self.register, self.lexicon, self._crown_ids)

    def facts_for(self, kind: str, part: str, ask: FamilyAsk, limit: int) -> list[Fact]:
        function = FUNCTIONS.get(kind)
        return function(self.ctx, part)[:limit] if function else []

    def locate(self, ref: RowRef) -> tuple[Source, str] | None:
        source = self.register.sources.get(ref.file)
        if source is None:
            return None
        try:
            if ref.field == KEY and ref.row is not None:
                for layer in self.register.layers:
                    if layer.primary.source_id == ref.file and 0 < ref.row <= len(layer.records):
                        record = layer.records[ref.row - 1]
                        return source, format_locator(Key(self.register.key, str(record.values.get(self.register.key))))
                return None
            if ref.field == LINE and ref.row:
                return source, format_locator(Line(ref.row))
            return source, format_locator(Pointer(()))
        except LocatorError:
            return None


class TreesProvider:
    name = "trees"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_trees

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> _Recognized | None:
        lexicon = load_lexicon()
        own = tuple(sorted((sid, sources[sid].sha256) for sid in question.source_ids if sid in sources))
        key = (str(data_dir), own)
        try:
            register = _CACHE.get(key) or load_register(question, sources, data_dir, settings.readers, lexicon)
        except RegisterError as error:
            raise NotRecognized(error.code) from error
        if key not in _CACHE:
            if len(_CACHE) >= _CACHE_SIZE:
                _CACHE.pop(next(iter(_CACHE)))
            _CACHE[key] = register
        mentions = extract(question.question, register, lexicon)
        return _Recognized(register, mentions, question, lexicon)
