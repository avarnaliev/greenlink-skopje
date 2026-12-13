"""The program's parts and ops (phases 2 and 3, experiment of 29.11.2026): the program proposes, the model only
chooses among the program's candidates, and the program checks.

Phase 2 splits the question into the parts its answer must state, one part for each element (the convention of the
owner's measurement, 29.11.2026): an entity named, a value, a yes or no. The question is cut into pieces where package
B2 cuts it (a question word after "and", ";", a stop or a comma), where a request starts after a stop, ";" or "and"
("Give the amount"), also after a condition ("? If yes, name ...", "? If so, how many ..."), and where a possessive
starts after "and" ("and its length"). Then each piece gives its elements:
  an entity with a superlative pair ("Which wards have the highest and the lowest ...") is two entities, the highest
  first as written;
  a piece that refers back to earlier entities ("and what are the shares?", "and its length", "how many does each
  have?") is one value for each of them when it is plural, else one for the last, each right after its entity;
  a yes/no question followed by a request or a question for a value is the yes or no and that value;
  a request for both values ("Give both areas"), and "both" or "each" after a yes/no comparison, is two values;
  a request after any other part may restate it or ask for more (not certain): merged when its type is that of the
  part before, else apart;
  a list followed by "and their ..." may be one list or two (not certain);
  a later question or possessive of no known shape is a value after a yes/no question, else a part of its own or
  more words of the part before (not certain), a name when it asks for one, else a decimal, of no known type.
A first piece of no known shape without a question word goes with the next ("In the old town, how many ..."). A part's
type is that of package B2 for its piece, else by its words (a name request, a percentage, an op phrase, a request
for a number); a value that refers back takes the type of its entity's measure.
Decimals go only to a percentage or a decimal, and only when the question or its Context asks for them.

Each uncertain choice gives one more candidate, that choice the other way; the candidates are at most `most`, the
program's own reading first. The split is certain when it is the only one and every part has a known type.

Phase 3 proposes the op of each part of the chosen split (propose_ops); a part with one op is certain.

The model is asked only what the program is not certain of: one call (and program_parts_attempts - 1 retries) for the
split, one for all the open ops together, without thinking, by letters shuffled by the question's id, or "none". A
reply that is no such choice is asked again with its problem; a call that does not fit the question's budget is not
sent. "none", or no valid choice, for the split leaves the question to the understanding call as before; for an op it
leaves that op to the understanding call. The understanding call then gets the parts (parts_block). Its reading is
never poured into the program's parts (reviews 1 and 2 of phases 2-3): only a reading in order with them (in_order:
as many parts, each certain op of the program at its place, never an op the model chose in phase 3; decision of
30.11.2026) takes their types by place (type_parts); any
other is asked once more with the parts as mandatory, and the reply is taken only when it is in order
(prepare_understanding).
"""

import hashlib
import random
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

from genai_skopje.answering.checks import (EXPECTED_COUNT, EXPECTED_PERCENTAGE, DecimalInstruction, asked_decimals,
                                           asks_count, asks_number, decimal_instructions, is_yes_no, words_re)
from genai_skopje.answering.config import AnsweringSettings
from genai_skopje.answering.lexicon import KNOWN_OPS, Lexicon, find_phrases, phrase_pattern
from genai_skopje.answering.loop import LENGTH, NO_ROOM, question_text
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.answering.question_values import (EXPECTED_DECIMAL, EXPECTED_LIST, EXPECTED_TEXT, EXPECTED_YES_NO,
                                                    RELATIVE_WORDS, answer_kind, clause_splitter)
from genai_skopje.answering.understanding import Part, Understanding, ask_understanding, ops_text
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import PackingSettings, estimate_tokens

# The ops of the lexicon the program proposes by name (lexicon.KNOWN_OPS).
COUNT, SUM, AVG, SHARE, CHANGE, MAX, MIN, VALUE, LIST, COMPARE = KNOWN_OPS
_NUMBERS = (EXPECTED_COUNT, EXPECTED_PERCENTAGE, EXPECTED_DECIMAL)
# How a piece starts: the question's start, a question word, a request or a possessive; and the weak starts (review 1
# of phases 2-3), never certain: "and" before a determiner ("the name and the area"), "and" before an auxiliary ("and
# is it ..."), and a question word of a relative clause ("... and which are lit").
_FIRST, _QUESTION, _REQUEST, _POSSESSIVE = "first", "question", "request", "possessive"
_COORDINATION, _LATER_YES_NO, _RELATIVE = "coordination", "later_yes_no", "relative"
# A comma before an inverted question (", when did ..."): a question, never a relative clause.
_INVERSION = "inversion"
_WEAK = (_COORDINATION, _LATER_YES_NO, _RELATIVE)
# Of two cuts at the same place, the stronger one.
_PRIORITY = {_QUESTION: 0, _INVERSION: 0, _REQUEST: 1, _POSSESSIVE: 2, _LATER_YES_NO: 3, _COORDINATION: 4}
# A word that may be the plural of a noun: longer than three letters, ending in s but not ss.
_PLURAL_RE = re.compile(r"\b([a-z]{3,}?)(?:ies|es|s)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z]+", re.IGNORECASE)


@dataclass(frozen=True)
class PartWords:
    """The words of phase 2, from the settings."""
    question_words: tuple[str, ...]
    requests: tuple[str, ...]
    name_requests: tuple[str, ...]
    references: tuple[str, ...]
    possessives: tuple[str, ...]
    plural: tuple[str, ...]
    percent_words: tuple[str, ...]
    conditions: tuple[str, ...]
    mode_words: tuple[str, ...]
    determiners: tuple[str, ...]
    respectively: tuple[str, ...]
    min_words: tuple[str, ...]
    and_prepositions: tuple[str, ...]
    measure_questions: tuple[str, ...]
    comma_do: tuple[str, ...]
    comma_noun: tuple[str, ...]
    points: tuple[str, ...]
    both_words: tuple[str, ...]
    each_words: tuple[str, ...]
    comparison_words: tuple[str, ...]
    scope_stop_words: tuple[str, ...]
    imperatives: tuple[str, ...]
    entity_words: tuple[str, ...]
    value_entity_words: tuple[str, ...]
    amount_words: tuple[str, ...]
    do_words: tuple[str, ...]

    @classmethod
    def from_settings(cls, answering: AnsweringSettings) -> "PartWords":
        return cls(answering.expected_answer_part_words, answering.program_parts_requests,
                   answering.program_parts_name_requests, answering.program_parts_references,
                   answering.program_parts_possessives, answering.program_parts_plural,
                   answering.program_parts_percent_words, answering.program_parts_conditions,
                   answering.program_parts_mode_words, answering.program_parts_determiners,
                   answering.program_parts_respectively, answering.program_parts_min_words,
                   answering.program_parts_and_prepositions, answering.program_parts_measure_questions,
                   answering.program_parts_comma_do, answering.program_parts_comma_noun,
                   answering.program_parts_points_words, answering.program_parts_both_words,
                   answering.program_parts_each_words, answering.program_parts_comparison_words,
                   answering.program_parts_scope_stop_words, answering.program_parts_imperatives,
                   answering.program_parts_entity_words, answering.program_parts_value_entity_words,
                   answering.program_parts_amount_words, answering.program_parts_do_words)


@dataclass(frozen=True)
class ProgramPart:
    """One part of the answer: the words of the question it stands for, its answer type and decimals, the op a
    superlative gives it ("" for none), whether its type comes from a rule (not the default), and its op once phase 3
    settled it ("" while it is open), by the program (certain) or by the model's choice."""
    span: str
    answer_type: str
    decimals: int | None = None
    hint: str = ""
    typed: bool = True
    op: str = ""
    # The superlative came from the entity this value refers to, not from its own words (review 1 of phases 2-3).
    inherited: bool = False
    # The op is the one the model chose among the program's candidates in phase 3, not a certain op of the program.
    op_by_model: bool = False


@dataclass(frozen=True)
class Split:
    parts: tuple[ProgramPart, ...]


@dataclass(frozen=True)
class Candidates:
    """The candidate splits, the program's own reading first, and whether that one is certain."""
    splits: tuple[Split, ...]
    certain: bool


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    kind: str
    answer_type: str
    typed: bool
    # MAX and MIN of the piece's superlatives, in the order written.
    supers: tuple[str, ...]


@dataclass
class _Draft:
    start: int
    end: int
    answer_type: str
    typed: bool = True
    hint: str = ""
    entity: bool = False
    inherited: bool = False


def program_lexicon(lexicon: Lexicon, words: PartWords) -> Lexicon:
    """`lexicon` with the program's own words of a minimum (program_parts_min_words, "fewest"; review 1 of phases 2-3)
    among the MIN phrases, for the program's parts only: the understanding call keeps the lexicon as it is, so that
    with the switch off nothing changes."""
    known = {phrase for names in lexicon.phrases.values() for phrases in names.values() for phrase in phrases}
    extra = tuple(word for word in words.min_words if word not in known)
    if not extra:
        return lexicon
    ops = dict(lexicon.phrases["ops"]) | {MIN: (*lexicon.phrases["ops"].get(MIN, ()), *extra)}
    return replace(lexicon, phrases=dict(lexicon.phrases) | {"ops": ops})


def phrase_ops(text: str, lexicon: Lexicon) -> tuple[str, ...]:
    """The ops `text` names by the lexicon's phrases, in order; a phrase of [ops_any] ("how many") names none."""
    open_phrases = set(lexicon.op_any)
    return tuple(name for table, name, start, end in find_phrases(lexicon, text)
                 if table == "ops" and " ".join(text[start:end].lower().split()) not in open_phrases)


@lru_cache(maxsize=32)
def _starts(words: tuple[str, ...]) -> re.Pattern[str] | None:
    found = words_re(words)
    return None if found is None else re.compile(rf"^\W*{found.pattern}", re.IGNORECASE)


@lru_cache(maxsize=32)
def _cut_res(words: PartWords) -> tuple[tuple[re.Pattern[str], str], ...]:
    """Where a piece starts, with the kind of its start."""
    found = []
    # "how deep" is a question word of its own: a question for a value (decision of 30.11.2026).
    question_words = words.question_words + words.measure_questions
    question = clause_splitter(question_words)
    conditions = words_re(words.conditions)
    asked = words_re(question_words)
    request = words_re(words.requests)
    if conditions is not None:
        # "If yes, name ...", "If so, how many ...": the condition goes with the separator.
        for starts, kind in ((request, _REQUEST), (asked, _QUESTION)):
            if starts is not None:
                found.append((re.compile(rf"(?:,?\s+and\s+|;\s*|[.?!]\s+){conditions.pattern}\s*,?\s*"
                                         rf"(?={starts.pattern})", re.IGNORECASE), kind))
    if question is not None:
        found.append((question, _QUESTION))
    prepositions = words_re(words.and_prepositions)
    if prepositions is not None and asked is not None:
        # "and for how many", "and by what", "and on which": a preposition and a question word after "and".
        found.append((re.compile(rf",?\s+and\s+(?={prepositions.pattern}\s+{asked.pattern})", re.IGNORECASE),
                      _QUESTION))
    if request is not None:
        found.append((re.compile(rf"(?:,?\s+and\s+|;\s*|[.?!]\s+)(?={request.pattern})", re.IGNORECASE), _REQUEST))
    possessive = words_re(words.possessives)
    if possessive is not None:
        found.append((re.compile(rf",?\s+and\s+(?={possessive.pattern})", re.IGNORECASE), _POSSESSIVE))
    return tuple(found)


def _inversions(words: PartWords, auxiliaries: re.Pattern[str] | None) -> re.Pattern[str]:
    """A comma before an inverted question: ", when did ...", ", which park is ..."; a relative clause has no
    inversion (decision of 30.11.2026)."""
    options = []
    after_do, do = words_re(words.comma_do), words_re(words.do_words)
    if after_do is not None and do is not None:
        options.append(rf"{after_do.pattern}\s+{do.pattern}")
    noun = words_re(words.comma_noun)
    if noun is not None and auxiliaries is not None:
        options.append(rf"{noun.pattern}\s+\w+\s+{auxiliaries.pattern}")
    return re.compile(rf",\s+(?=(?:{'|'.join(options)}))" if options else r"(?!)", re.IGNORECASE)


def _super_re(lexicon: Lexicon) -> re.Pattern[str] | None:
    return words_re(tuple(phrase for op in (MAX, MIN) for phrase in lexicon.phrases["ops"].get(op, ())))


def _statements(question: str, words: PartWords, lexicon: Lexicon) -> list[tuple[int, int]]:
    """The statements of `question` (decision of 30.11.2026, review 1): the sentences that end with a stop, start with
    no request, question word, condition or auxiliary, hold no question word and no request or imperative anywhere,
    and are not the last sentence; as (start, end) with the stop inside. A sentence that ends with "?" is never
    one."""
    starts = [pattern for pattern in (_starts(words.requests), _starts(words.question_words),
                                      _starts(words.conditions), _starts(lexicon.yes_no_auxiliaries))
              if pattern is not None]
    inside = [pattern for pattern in (words_re(words.question_words + words.measure_questions),
                                      words_re(words.requests + words.imperatives)) if pattern is not None]
    found, start = [], 0
    for match in re.finditer(r"(?<=[.?!])\s+", question):
        sentence = question[start:match.start()]
        if (sentence.rstrip().endswith(".") and not any(pattern.match(sentence) for pattern in starts)
                and not any(pattern.search(sentence) for pattern in inside)):
            found.append((start, len(question[:match.start()].rstrip())))
        start = match.end()
    return found


def _cuts(question: str, words: PartWords, lexicon: Lexicon) -> list[tuple[int, int, str]]:
    """The separators of the pieces in order, none overlapping another; the stronger of two at the same place."""
    found = [(match.start(), _PRIORITY[kind], match.end(), kind) for pattern, kind in _cut_res(words)
             for match in pattern.finditer(question) if match.end() > match.start()]
    auxiliaries = words_re(lexicon.yes_no_auxiliaries)
    found += [(match.start(), _PRIORITY[_INVERSION], match.end(), _INVERSION)
              for match in _inversions(words, auxiliaries).finditer(question)]
    if auxiliaries is not None:
        found += [(match.start(), _PRIORITY[_LATER_YES_NO], match.end(), _LATER_YES_NO)
                  for match in re.finditer(rf",?\s+and\s+(?={auxiliaries.pattern})", question, re.IGNORECASE)]
        # A yes/no question in a new sentence (decision of 30.11.2026).
        found += [(match.start(), _PRIORITY[_QUESTION], match.end(), _QUESTION)
                  for match in re.finditer(rf"[.?!]\s+(?={auxiliaries.pattern})", question, re.IGNORECASE)]
    determiners = words_re(words.determiners)
    supers = _super_re(lexicon)
    between = words_re(lexicon.phrases["comparators"].get("between", ()))
    if determiners is not None:
        for match in re.finditer(rf"\s+and\s+(?={determiners.pattern}\s)", question, re.IGNORECASE):
            after, before = question[match.end():], question[:match.start()]
            # "the highest and the lowest" is a pair, "between A and the B" a range: no element of its own.
            if supers is not None and re.match(rf"(?:{determiners.pattern}\s+)?{supers.pattern}", after,
                                               re.IGNORECASE):
                continue
            if between is not None and re.search(rf"{between.pattern}(?:(?!\band\b).)*$", before,
                                                 re.IGNORECASE | re.DOTALL):
                continue
            found.append((match.start(), _PRIORITY[_COORDINATION], match.end(), _COORDINATION))
    relative = words_re(tuple(RELATIVE_WORDS))
    kept: list[tuple[int, int, str]] = []
    # No cut inside a statement: its question words are no part.
    statements = _statements(question, words, lexicon)
    found = [cut for cut in found if not any(begin <= cut[0] < stop - 1 for begin, stop in statements)]
    for start, _, end, kind in sorted(found):
        if kept and start < kept[-1][1]:
            continue
        if (kind == _QUESTION and relative is not None and auxiliaries is not None
                and re.match(rf"{relative.pattern}\s+{auxiliaries.pattern}", question[end:], re.IGNORECASE)):
            kind = _RELATIVE
        kept.append((start, end, kind))
    return kept


def _percent_re(words: tuple[str, ...]) -> re.Pattern[str] | None:
    """A percent word or its plural, as a whole word ("shares", never "shared"; review 1 of phases 2-3)."""
    return words_re((*words, *(f"{word}s" for word in words if word[-1:].isalpha())))


def _asks_mode(text: str, lexicon: Lexicon, mode_words: tuple[str, ...]) -> bool:
    """True when a superlative of the lexicon stands right before a word of `mode_words` ("the most common"): the
    question asks which, not for a value (review 1 of phases 2-3)."""
    modes = words_re(mode_words)
    supers = words_re(tuple(phrase for op in (MAX, MIN) for phrase in lexicon.phrases["ops"].get(op, ())))
    return (modes is not None and supers is not None
            and re.search(rf"{supers.pattern}\s+{modes.pattern}", text, re.IGNORECASE) is not None)


def _asks_entity(text: str, lexicon: Lexicon, words: PartWords) -> bool:
    """True when `text` asks "which X" or "what X" (after a lead phrase or a preposition) and says a superlative of
    the lexicon: it asks for the entity, not for the number it is the most of; never "how many/much", "what is ...",
    a relative clause, or "what share" (decision of 30.11.2026)."""
    amount, entity = words_re(words.amount_words), words_re(words.entity_words)
    if not _supers(text, lexicon) or entity is None or (amount is not None and amount.search(text)):
        return False
    value, do = words_re(words.value_entity_words), words_re(words.do_words)
    if value is not None and do is not None and re.search(rf"{value.pattern}[^?]*?{do.pattern}", text, re.IGNORECASE):
        return False
    prepositions, auxiliaries = words_re(words.and_prepositions), words_re(lexicon.yes_no_auxiliaries)
    percent = _percent_re(words.percent_words)
    skip = "|".join(found.pattern for found in (auxiliaries, percent) if found is not None)
    lead = rf"(?:{prepositions.pattern}\s+)?" if prepositions is not None else ""
    ask = rf"{entity.pattern}\s+(?!(?:{skip})(?!\w))" if skip else rf"{entity.pattern}\s+"
    return re.match(rf"\W*(?:[^,.?]{{1,80}},\s*)?{lead}{ask}\w", text, re.IGNORECASE) is not None


def _is_yes_no(text: str, lexicon: Lexicon, words: PartWords) -> bool:
    """True for a yes/no question of the package's grammar, or one after an introductory phrase with a comma that has
    no question word ("Despite the closure, were ...", "In the file, are ..."; decision of 30.11.2026)."""
    if is_yes_no(text):
        return True
    auxiliaries, asked = words_re(lexicon.yes_no_auxiliaries), words_re(words.question_words)
    lead = re.match(r"\W*([^,?.]{1,80}),\s*(.*)", text, re.DOTALL)
    return (auxiliaries is not None and lead is not None and (asked is None or asked.search(lead[1]) is None)
            and re.match(auxiliaries.pattern, lead[2], re.IGNORECASE) is not None)


def span_type(text: str, context: str, decimals: int | None, lexicon: Lexicon,
              words: PartWords) -> tuple[str, bool]:
    """The answer type of the piece `text` and whether a rule gave it (text by default)."""
    if _is_yes_no(text, lexicon, words):
        return EXPECTED_YES_NO, True
    points = words_re(words.points)
    if points is not None and points.search(text):
        return EXPECTED_DECIMAL, True
    kind = answer_kind(text, context, decimals)
    if kind in (None, EXPECTED_COUNT, EXPECTED_PERCENTAGE, EXPECTED_DECIMAL) and _asks_entity(text, lexicon, words):
        return EXPECTED_TEXT, True
    if kind:
        return kind, True
    name = _starts(words.name_requests)
    if (name is not None and name.search(text)) or _asks_mode(text, lexicon, words.mode_words):
        return EXPECTED_TEXT, True
    percent = _percent_re(words.percent_words)
    if percent is not None and percent.search(text):
        return EXPECTED_PERCENTAGE, True
    ops = phrase_ops(text, lexicon)
    if any(op in ops for op in ("SUM", "AVG", "CHANGE")):
        return EXPECTED_DECIMAL, True
    if "COUNT" in ops:
        return EXPECTED_COUNT, True
    request = _starts(words.requests)
    measure = words_re(words.measure_questions)
    if (asks_number(text) or MAX in ops or MIN in ops or (request is not None and request.search(text))
            or (measure is not None and measure.search(text))):
        return EXPECTED_DECIMAL, True
    return EXPECTED_TEXT, False


def _measure_type(text: str, context: str, lexicon: Lexicon, words: PartWords) -> str:
    """The type of the value of an entity asked for by `text`: a percentage, a count or a decimal."""
    percent = _percent_re(words.percent_words)
    if percent is not None and percent.search(text):
        return EXPECTED_PERCENTAGE
    if "COUNT" in phrase_ops(text, lexicon) or asks_count(text, context, number_of=True):
        return EXPECTED_COUNT
    return EXPECTED_DECIMAL


def _supers(text: str, lexicon: Lexicon) -> tuple[str, ...]:
    return tuple(op for op in phrase_ops(text, lexicon) if op in (MAX, MIN))


def _pieces(question: str, context: str, decimals: int | None, lexicon: Lexicon,
            words: PartWords) -> list[_Piece]:
    bounds: list[tuple[int, int, str]] = []
    start, kind = 0, _FIRST
    for cut_start, cut_end, cut_kind in _cuts(question, words, lexicon):
        bounds.append((start, cut_start, kind))
        start, kind = cut_end, cut_kind
    bounds.append((start, len(question), kind))
    bounds = [(s, e, k) for s, e, k in bounds if question[s:e].strip()]
    question_word = words_re(words.question_words)
    statements = _statements(question, words, lexicon)
    found: list[_Piece] = []
    carry: int | None = None
    for index, (start, end, kind) in enumerate(bounds):
        text = question[start:end]
        answer_type, typed = span_type(text, context, decimals, lexicon, words)
        statement = any(begin <= start and end <= stop + 1 for begin, stop in statements)
        if (index == 0 and len(bounds) > 1 and (statement or (not typed and (
                question_word is None or question_word.search(text) is None)))):
            carry = start
            continue
        if carry is not None:
            start, kind, carry = carry, _FIRST, None
        found.append(_Piece(start, end, kind, answer_type, typed, _supers(text, lexicon)))
    return found


def _stems(text: str) -> set[str]:
    return {word.lower() for word in _WORD_RE.findall(text)}


def _repeats(text: str, earlier: set[str]) -> bool:
    """True when `text` has the plural of a word of `earlier` ("the shares" after "the highest share")."""
    for match in _PLURAL_RE.finditer(text):
        word = match[0].lower()
        if word.endswith("ss"):
            continue
        forms = {word[:-1], word[:-2], f"{word[:-3]}y" if word.endswith("ies") else word[:-1]}
        if forms & earlier:
            return True
    return False


class _Walk:
    """One reading of the pieces: each uncertain choice is taken by default, or the other way when its number is in
    `flips`; `open` counts the uncertain choices met."""

    def __init__(self, question: str, context: str, lexicon: Lexicon, words: PartWords,
                 flips: frozenset[int]) -> None:
        self.question, self.context, self.lexicon, self.words, self.flips = question, context, lexicon, words, flips
        self.slots: list[list[_Draft]] = []
        self.entities: list[tuple[int, _Piece]] = []
        self.open = 0

    def choose(self, default: bool) -> bool:
        number, self.open = self.open, self.open + 1
        return default != (number in self.flips)

    def add(self, draft: _Draft) -> None:
        self.slots.append([draft])

    def merge(self, piece: _Piece) -> None:
        self.slots[-1][-1].end = piece.end

    def refers(self, piece: _Piece) -> bool:
        text = self.question[piece.start:piece.end]
        references = words_re(self.words.references)
        earlier = set().union(*(_stems(self.question[p.start:p.end]) for _, p in self.entities))
        return (references is not None and references.search(text) is not None) or _repeats(text, earlier)

    def plural(self, piece: _Piece) -> bool:
        text = self.question[piece.start:piece.end]
        plural = words_re(self.words.plural)
        return (plural is not None and plural.search(text) is not None) or _repeats(
            text, set().union(*(_stems(self.question[p.start:p.end]) for _, p in self.entities)))

    def pair(self, piece: _Piece) -> bool:
        """Whether a piece with both superlatives is two parts (review 1 of phases 2-3): certainly when they stand
        side by side ("the highest and the lowest"); for a difference or a range of them ("the difference between
        the highest and the lowest") one part by default, else two by default, neither certain."""
        if MAX not in piece.supers or MIN not in piece.supers:
            return False
        text = self.question[piece.start:piece.end]
        supers = _super_re(self.lexicon)
        determiners = words_re(self.words.determiners)
        between = words_re(self.lexicon.phrases["comparators"].get("between", ()))
        if _changes(text, self.lexicon) or (between is not None and between.search(text)):
            return self.choose(False)
        side = rf"{supers.pattern}\s+and\s+(?:{determiners.pattern}\s+)?{supers.pattern}" if supers and determiners \
            else None
        return True if side and re.search(side, text, re.IGNORECASE) else self.choose(True)

    def entity(self, piece: _Piece) -> None:
        pair = self.pair(piece)
        for hint in (dict.fromkeys(piece.supers) if pair else (piece.supers[:1] or ("",))):
            self.entities.append((len(self.slots), piece))
            self.add(_Draft(piece.start, piece.end, EXPECTED_TEXT if pair else piece.answer_type, hint=hint,
                            entity=True))

    def values(self, piece: _Piece) -> None:
        """A piece that refers back: one value for each earlier entity when plural, else for the last."""
        targets = self.entities if self.plural(piece) and len(self.entities) > 1 else self.entities[-1:]
        for slot, entity in targets:
            answer_type = (piece.answer_type if piece.typed and piece.answer_type in _NUMBERS
                           else _measure_type(self.question[entity.start:entity.end], self.context, self.lexicon,
                                              self.words))
            self.slots[slot].append(_Draft(piece.start, piece.end, answer_type, hint=self.slots[slot][0].hint,
                                           inherited=bool(self.slots[slot][0].hint)))
        if len(self.entities) < 2 and self.has(piece, self.words.both_words):
            # "both" with fewer than two entities before it: two values (decision of 30.11.2026).
            self.slots[targets[-1][0]].append(replace(self.slots[targets[-1][0]][-1]))

    def has(self, piece: _Piece, found: tuple[str, ...]) -> bool:
        pattern = words_re(found)
        return pattern is not None and pattern.search(self.question[piece.start:piece.end]) is not None

    def two_values(self, piece: _Piece, last: _Draft) -> bool:
        """"both", or "each" after a yes/no question that compares two things, right after that yes/no question: two
        values (decision of 30.11.2026), unless two entities came before."""
        if last.answer_type != EXPECTED_YES_NO or len(self.entities) >= 2:
            return False
        before = self.question[self.slots[-1][0].start:self.slots[-1][0].end]
        return self.has(piece, self.words.both_words) or (
            self.has(piece, self.words.each_words) and words_re(self.words.comparison_words) is not None
            and words_re(self.words.comparison_words).search(before) is not None)

    def piece(self, piece: _Piece) -> None:
        self.place(piece)
        self.respectively(piece)

    def respectively(self, piece: _Piece) -> None:
        """A piece with "respectively" is one part for each item it joins, by default, or one (not certain)."""
        text = self.question[piece.start:piece.end]
        found = words_re(self.words.respectively)
        mark = found.search(text) if found is not None else None
        if mark is None or piece.answer_type == EXPECTED_YES_NO or not self.choose(True):
            return
        items = 1 + len(re.findall(r",\s+(?!and\b)|\s+and\s+", text[:mark.start()].rstrip(" ,")))
        last = self.slots[-1][-1]
        for _ in range(max(items, 2) - 1):
            self.add(_Draft(last.start, last.end, last.answer_type, last.typed))

    def weak(self, piece: _Piece) -> None:
        """A piece after a weak start: a part of its own or more words of the last, never certain; a relative clause
        stays with the last by default."""
        if not self.choose(piece.kind != _RELATIVE):
            self.merge(piece)
        elif piece.supers and self.slots[-1][0].entity:
            # "... and the one with the fewest": one more entity.
            self.entities.append((len(self.slots), piece))
            self.add(_Draft(piece.start, piece.end, EXPECTED_TEXT, hint=piece.supers[0], entity=True))
        elif piece.typed:
            self.add(_Draft(piece.start, piece.end, piece.answer_type))
        else:
            self.add(_Draft(piece.start, piece.end, self.unknown_type(piece), typed=False))

    def place(self, piece: _Piece) -> None:
        last = self.slots[-1][-1] if self.slots else None
        if last is not None and piece.kind in _WEAK:
            self.weak(piece)
            return
        is_entity = piece.typed and (piece.answer_type == EXPECTED_TEXT
                                     or (piece.answer_type == EXPECTED_LIST and bool(piece.supers)))
        if is_entity and piece.kind != _POSSESSIVE:
            self.entity(piece)
            return
        if last is None:
            self.number(piece)
            return
        if self.two_values(piece, last):
            answer_type = piece.answer_type if piece.typed and piece.answer_type in _NUMBERS else EXPECTED_DECIMAL
            for _ in range(2):
                self.add(_Draft(piece.start, piece.end, answer_type))
            return
        if self.entities and piece.answer_type != EXPECTED_YES_NO and self.refers(piece):
            self.values(piece)
            return
        if last.answer_type == EXPECTED_LIST and piece.kind == _POSSESSIVE:
            if self.choose(True):
                self.add(_Draft(piece.start, piece.end, EXPECTED_LIST))
            else:
                self.merge(piece)
            return
        if piece.kind == _REQUEST and last.answer_type != EXPECTED_YES_NO and not self.both(piece):
            if self.choose(piece.answer_type != last.answer_type):
                self.number(piece)
            else:
                self.merge(piece)
            return
        if not piece.typed and piece.kind != _FIRST and last.answer_type == EXPECTED_YES_NO:
            # A yes/no question and a question or request for a value (the convention of 29.11.2026).
            self.add(_Draft(piece.start, piece.end, EXPECTED_DECIMAL))
            return
        if not piece.typed:
            # A later question or possessive of no known shape: a part of its own, or more words of the last.
            if self.choose(True):
                self.add(_Draft(piece.start, piece.end, self.unknown_type(piece), typed=False))
            else:
                self.merge(piece)
            return
        self.number(piece)

    def unknown_type(self, piece: _Piece) -> str:
        """A question of no known shape: a name when it asks for one, else a value."""
        name = words_re(self.words.name_requests, endings=True)
        text = self.question[piece.start:piece.end]
        return EXPECTED_TEXT if name is not None and name.search(text) else EXPECTED_DECIMAL

    def both(self, piece: _Piece) -> bool:
        text = " ".join(self.question[piece.start:piece.end].lower().split())
        return any(re.search(phrase_pattern(phrase), text) for phrase in self.lexicon.both_phrases)

    def number(self, piece: _Piece) -> None:
        """A part of its own; a superlative pair of numbers is two, a request for both values two."""
        if piece.answer_type in _NUMBERS and self.pair(piece):
            for hint in dict.fromkeys(piece.supers):
                self.add(_Draft(piece.start, piece.end, piece.answer_type, piece.typed, hint))
            return
        both = MAX in piece.supers and MIN in piece.supers
        self.add(_Draft(piece.start, piece.end, piece.answer_type, piece.typed,
                        piece.supers[0] if piece.answer_type in _NUMBERS and piece.supers and not both else ""))
        if piece.answer_type in _NUMBERS and self.both(piece):
            self.slots[-1].append(_Draft(piece.start, piece.end, piece.answer_type, piece.typed))


def _scope_stems(text: str, stops: frozenset[str]) -> set[str]:
    """The words of `text` without their plural ending ("areas" -> "area"), the stop words left out."""
    found = set()
    for word in _WORD_RE.findall(text.lower()):
        if len(word) > 1 and word not in stops:
            found.add(word[:-3] + "y" if word.endswith("ies") else word[:-2] if re.search(r"(?:ss|x|ch|sh)es$", word)
                      else word[:-1] if word.endswith("s") and not word.endswith("ss") else word)
    return found


def _part_decimals(span: str, answer_type: str, rules: Sequence[DecimalInstruction], words: PartWords,
                   spans: Sequence[str]) -> int | None:
    """The decimals of a part (decision of 30.11.2026, refined the same day): those of the instruction that names its
    quantity (a percentage by an instruction that names a percentage, another number by a word its span shares with
    the scope); else those of an instruction for every number; else those of an instruction whose scope matches no
    part of the question and names no percentage (a general one); else none, so that the reading's own decimals
    stay. An instruction that names another part of the question, or a percentage for a part that is none, never
    applies."""
    if answer_type not in (EXPECTED_PERCENTAGE, EXPECTED_DECIMAL):
        return None
    stops, percent = frozenset(words.scope_stop_words), _percent_re(words.percent_words)
    points = words_re(words.points)
    own, others = _scope_stems(span, stops), set().union(*(_scope_stems(other, stops) for other in spans))
    general: list[int] = []
    unmatched: list[int] = []
    scoped: list[tuple[int, int]] = []
    for rule in rules:
        scope = _scope_stems(rule.scope, stops)
        if not scope:
            general.append(rule.decimals)
        elif percent is not None and percent.search(points.sub("", rule.scope) if points else rule.scope):
            if answer_type == EXPECTED_PERCENTAGE:
                scoped.append((0, rule.decimals))
        elif scope & own and answer_type != EXPECTED_PERCENTAGE:
            scoped.append((len(scope & own), rule.decimals))
        elif not scope & others:
            unmatched.append(rule.decimals)
    if scoped:
        return max(scoped)[1]
    return max(general or unmatched, default=None)


def _parts(question: str, drafts: list[_Draft], rules: Sequence[DecimalInstruction],
           words: PartWords) -> tuple[ProgramPart, ...]:
    spans = [question[draft.start:draft.end] for draft in drafts]
    return tuple(ProgramPart(span.strip(), draft.answer_type,
                             _part_decimals(span, draft.answer_type, rules, words, spans),
                             draft.hint, draft.typed, inherited=draft.inherited)
                 for draft, span in zip(drafts, spans, strict=True))


def split_candidates(question: str, context: str, lexicon: Lexicon, words: PartWords, most: int) -> Candidates:
    """The candidate splits of `question` (see the module), at most `most`."""
    lexicon = program_lexicon(lexicon, words)
    if not question.strip():
        return Candidates((), False)
    decimals = max((found for found in (asked_decimals(question), asked_decimals(context)) if found is not None),
                   default=None)
    pieces = _pieces(question, context, decimals, lexicon, words)
    rules = [*decimal_instructions(context), *decimal_instructions(question)]

    def walk(flips: frozenset[int]) -> tuple[Split, int]:
        reading = _Walk(question, context, lexicon, words, flips)
        for piece in pieces:
            reading.piece(piece)
        return Split(_parts(question, [draft for slot in reading.slots for draft in slot], rules,
                            words)), reading.open

    first, choices = walk(frozenset())
    splits = [first]
    for number in range(choices):
        other, _ = walk(frozenset({number}))
        if other not in splits:
            splits.append(other)
    certain = len(splits) == 1 and all(part.typed for part in first.parts)
    return Candidates(tuple(splits[:most]), certain)


def _changes(text: str, lexicon: Lexicon) -> bool:
    """True when `text` says a change, by the CHANGE phrases of the lexicon with their endings ("increased")."""
    found = words_re(lexicon.phrases["ops"].get(CHANGE, ()), endings=True)
    return found is not None and found.search(text) is not None


def propose_ops(part: ProgramPart, lexicon: Lexicon, most: int = 3) -> tuple[str, ...]:
    """The ops `part` may have, the program's proposal first, at most `most`; one op is a certain one, none an open
    op the understanding call chooses.

    A yes/no part is COMPARE. An entity, a list or a date takes the superlative its pattern gave it, else the
    superlatives of its words, else LIST for a list; otherwise its op is open (VALUE only by default is no evidence;
    review 1 of phases 2-3). A number takes, in order: the aggregations its words name (SUM, AVG, MAX, MIN, and CHANGE
    but for a percentage), the superlative of its pattern, the op of its type (COUNT for a count; for a percentage
    CHANGE when its words say a change, else SHARE), the other ops its words name, and last the superlative of the
    entity it refers to, never alone. A count drops a SHARE phrase, a percentage a COUNT phrase, a decimal both. A
    decimal with no op takes the ops "how many" may name besides a count and a share, else it is open."""
    if part.answer_type == EXPECTED_YES_NO:
        return (COMPARE,)
    own = phrase_ops(part.span, lexicon)
    if part.answer_type not in _NUMBERS:
        if part.hint:
            return (part.hint,)
        supers = tuple(dict.fromkeys(op for op in own if op in (MAX, MIN)))
        return supers[:most] or ((LIST,) if part.answer_type == EXPECTED_LIST else ())
    base = {EXPECTED_COUNT: COUNT, EXPECTED_DECIMAL: "",
            EXPECTED_PERCENTAGE: CHANGE if _changes(part.span, lexicon) else SHARE}[part.answer_type]
    dropped = {EXPECTED_COUNT: (SHARE,), EXPECTED_PERCENTAGE: (COUNT,), EXPECTED_DECIMAL: (COUNT, SHARE)}
    own = tuple(op for op in own if op not in dropped[part.answer_type])
    aggregations = (SUM, AVG, MAX, MIN) + (() if part.answer_type == EXPECTED_PERCENTAGE else (CHANGE,))
    own_hint, entity_hint = ("", part.hint) if part.inherited else (part.hint, "")
    ordered = [*(op for op in own if op in aggregations), own_hint, base, *own]
    found = tuple(dict.fromkeys(op for op in ordered if op))
    if found and entity_hint:
        found = tuple(dict.fromkeys((*found, entity_hint)))
    if not found:
        named = [ops for phrase, ops in lexicon.op_any.items()
                 if re.search(phrase_pattern(phrase), part.span, re.IGNORECASE)]
        found = tuple(dict.fromkeys(op for ops in named for op in ops if op not in (COUNT, SHARE)))
    return found[:most]


@dataclass(frozen=True)
class PartsLimits:
    """The calls of each phase (one, and attempts - 1 retries), the tokens of each call and the most candidates."""
    attempts: int
    max_tokens: int
    most: int


@dataclass
class PartsCounters:
    """The calls of each phase, whether its reading was certain (no call), and whether the understanding call's reply
    differed from the program's parts or ops."""
    p2_calls: int = 0
    p2_certain: int = 0
    p3_calls: int = 0
    p3_certain: int = 0
    p23_mismatch: int = 0
    # The understanding call asked once more with the program's parts as mandatory (decision of 30.11.2026).
    p23_again_calls: int = 0

    def counters(self) -> dict[str, int]:
        return {"p2_calls": self.p2_calls, "p2_certain": self.p2_certain, "p3_calls": self.p3_calls,
                "p3_certain": self.p3_certain, "p23_mismatch": self.p23_mismatch,
                "p23_again_calls": self.p23_again_calls}


_LETTERS = "ABCDEFGHIJ"
NONE = "none"
BAD_CHOICE = "bad_choice"
# What ends a phase without a choice, as its trace logs it.
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))
P2_STAGE, P3_STAGE = "understand_p2", "understand_p3"
# The path the reading took against the program's parts (decision of 30.11.2026), as the trace names it.
PATH_ORDER, PATH_AGAIN, PATH_MODEL = "order", "again", "model"


def option_letters(key: str, count: int) -> tuple[str, ...]:
    """The letter of each of `count` options, shuffled the same way for the same `key` (the question's id and the
    phase), so that "A" is not always the program's first."""
    letters = list(_LETTERS[:count])
    random.Random(int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16)).shuffle(letters)
    return tuple(letters)


def _type_text(part: ProgramPart) -> str:
    decimals = "" if part.decimals is None else f" with {part.decimals} decimal{'' if part.decimals == 1 else 's'}"
    return f"{part.answer_type}{decimals}"


def _split_text(split: Split) -> str:
    count = len(split.parts)
    items = "; ".join(f'{number}. "{part.span}" -> {_type_text(part)}'
                      for number, part in enumerate(split.parts, start=1))
    return f"{count} part{'' if count == 1 else 's'}: {items}"


def _part_dict(part: ProgramPart) -> dict[str, object]:
    return {"span": part.span, "answer_type": part.answer_type, "decimals": part.decimals, "hint": part.hint,
            "typed": part.typed}


@dataclass(frozen=True)
class _Asking:
    """What every call of the phases needs."""
    question: Question
    prompts: Prompts
    server: ModelServer
    budget: QuestionBudget
    cap: Callable[[], int | None]
    attempts: int
    packing: PackingSettings
    log: RunLog | None
    sleep: Callable[[float], None]

    def choose(self, name: str, fields: dict[str, str], schema: dict, read: Callable[[dict], object],
               stage: str) -> tuple[object | None, list[str]]:
        """The model's choice, read by `read` (an OutputError for a reply that is no choice), or None, with the code
        of each failed attempt; at most `attempts` calls, each only when `cap` gives it room."""
        failures: list[str] = []
        system = self.prompts.fill("understand_parts_system")
        previous = EMPTY
        try:
            for attempt in range(1, self.attempts + 1):
                limit = self.cap()
                if limit is None:
                    failures.append(NO_ROOM)
                    break
                user = self.prompts.fill(name, **fields, attempt=str(attempt), attempts=str(self.attempts),
                                         previous=previous)
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
                try:
                    reply = budgeted_chat(self.server, self.budget, messages, schema, self.estimate, log=self.log,
                                          sleep=self.sleep, cap=limit, think=False, stage=stage)
                    if reply.done_reason == LENGTH:
                        raise OutputError(LENGTH)
                    return read(read_json(reply.content)), failures
                except ServerProtocolError:
                    previous = "protocol_error"
                except OutputError as error:
                    previous = error.code
                failures.append(previous)
        except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
            failures.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
        return None, failures

    def estimate(self, messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], self.packing) for message in messages)


def _phase2(found: Candidates, asking: _Asking) -> tuple[Split | None, dict[str, object]]:
    """The split of phase 2: the certain one, the one the model chose, or None."""
    trace: dict[str, object] = {"candidates": [[_part_dict(part) for part in split.parts] for split in found.splits],
                                "certain": found.certain, "letters": {}, "choice": None, "chosen": None,
                                "failures": []}
    if not found.splits:
        return None, trace
    if found.certain:
        trace["chosen"] = 1
        return found.splits[0], trace
    letters = option_letters(f"{asking.question.id}:p2", len(found.splits))
    by_letter = dict(zip(letters, range(len(found.splits)), strict=True))
    trace["letters"] = {letter: index + 1 for letter, index in sorted(by_letter.items())}
    options = "\n".join(f"{letter}) {_split_text(found.splits[by_letter[letter]])}" for letter in sorted(by_letter))
    schema = {"type": "object", "properties": {"choice": {"type": "string", "enum": [*sorted(by_letter), NONE]}},
              "required": ["choice"]}

    def read(data: dict) -> str:
        choice = data.get("choice")
        if choice != NONE and choice not in by_letter:
            raise OutputError(BAD_CHOICE)
        return choice

    choice, trace["failures"] = asking.choose(
        "understand_parts_split", {"question": question_text(asking.question), "options": options}, schema, read,
        P2_STAGE)
    trace["choice"] = choice
    if choice is None or choice == NONE:
        return None, trace
    trace["chosen"] = by_letter[choice] + 1
    return found.splits[by_letter[choice]], trace


def _parts_text(parts: Sequence[ProgramPart], proposals: Sequence[tuple[str, ...]]) -> str:
    return "\n".join(f'{number}. "{part.span}" -> {_type_text(part)}, op {options[0] if len(options) == 1 else "?"}'
                     for number, (part, options) in enumerate(zip(parts, proposals, strict=True), start=1))


def _phase3(split: Split, lexicon: Lexicon, asking: _Asking,
            most: int) -> tuple[tuple[ProgramPart, ...], bool, dict[str, object]]:
    """The parts of `split` with their ops: the certain ones of the program, the ones the model chose, "" for the
    rest; whether every op was certain."""
    proposals = [propose_ops(part, lexicon, most) for part in split.parts]
    trace: dict[str, object] = {"proposals": [{"part": number, "options": list(options)}
                                              for number, options in enumerate(proposals, start=1)],
                                "letters": {}, "choices": None, "decision": [], "failures": []}
    open_parts = [number for number, options in enumerate(proposals, start=1) if len(options) > 1]
    chosen: dict[int, str] = {}
    if open_parts:
        letters = {number: dict(zip(option_letters(f"{asking.question.id}:p3:{number}", len(proposals[number - 1])),
                                    proposals[number - 1], strict=True))
                   for number in open_parts}
        trace["letters"] = {str(number): dict(sorted(by_letter.items())) for number, by_letter in letters.items()}
        options = "\n".join(f"Part {number}: " + "  ".join(f"{letter}) {op}"
                                                          for letter, op in sorted(letters[number].items()))
                            for number in open_parts)
        schema = {"type": "object", "properties": {"choices": {
            "type": "object", "properties": {str(number): {"type": "string", "enum": [*sorted(letters[number]), NONE]}
                                             for number in open_parts},
            "required": [str(number) for number in open_parts]}}, "required": ["choices"]}

        def read(data: dict) -> dict[str, str]:
            choices = data.get("choices")
            if not isinstance(choices, dict) or any(
                    choices.get(str(number)) != NONE and choices.get(str(number)) not in letters[number]
                    for number in open_parts):
                raise OutputError(BAD_CHOICE)
            return {str(number): choices[str(number)] for number in open_parts}

        reply, trace["failures"] = asking.choose(
            "understand_parts_ops", {"question": question_text(asking.question),
                                     "parts": _parts_text(split.parts, proposals), "options": options,
                                     "ops": ops_text(lexicon)}, schema, read, P3_STAGE)
        trace["choices"] = reply
        if isinstance(reply, dict):
            chosen = {number: letters[number].get(reply[str(number)], "") for number in open_parts}
    parts, decision = [], []
    for number, (part, options) in enumerate(zip(split.parts, proposals, strict=True), start=1):
        if len(options) == 1:
            op, by = options[0], "program"
        elif not options:
            op, by = "", "open"
        else:
            op = chosen.get(number, "")
            by = "model" if op else NONE if trace["choices"] is not None else "open"
        parts.append(replace(part, op=op, op_by_model=by == "model"))
        decision.append({"part": number, "op": op, "by": by})
    trace["decision"] = decision
    return tuple(parts), all(len(options) == 1 for options in proposals), trace


def read_parts(question: Question, lexicon: Lexicon, words: PartWords, prompts: Prompts, server: ModelServer,
               budget: QuestionBudget, *, room: Callable[[int], int | None], limits: PartsLimits,
               packing: PackingSettings, log: RunLog | None = None,
               sleep: Callable[[float], None] = time.sleep) -> tuple[tuple[ProgramPart, ...] | None, PartsCounters,
                                                                     dict[str, object]]:
    """Phases 2 and 3 for `question`: its parts with their types and ops ("" for an op left open), or None when the
    model chose none of the splits or no split could be chosen (the understanding call then reads the question as
    before); with the counters of the phases and their trace. Every call counts in `budget`, each only when `room`
    gives it its tokens; an unavailable server is left to the run."""
    counters = PartsCounters()
    lexicon = program_lexicon(lexicon, words)
    found = split_candidates(question.question, question.context, lexicon, words, limits.most)
    counters.p2_certain = int(found.certain)
    asking = _Asking(question, prompts, server, budget, lambda: room(limits.max_tokens), limits.attempts, packing,
                     log, sleep)
    calls = budget.calls
    split, phase2 = _phase2(found, asking)
    counters.p2_calls = budget.calls - calls
    trace: dict[str, object] = {"phase2": phase2}
    if split is None:
        return None, counters, trace
    calls = budget.calls
    parts, certain, trace["phase3"] = _phase3(split, lexicon, asking, limits.most)
    counters.p3_calls, counters.p3_certain = budget.calls - calls, int(certain)
    trace["parts"] = [_part_dict(part) | {"op": part.op} for part in parts]
    return parts, counters, trace


def parts_block(parts: Sequence[ProgramPart], prompts: Prompts) -> str:
    """The block that tells the understanding call the program's parts, each with its words, type and op ("choose"
    for an op left open)."""
    lines = "\n".join(f'{number}) "{part.span}" -> {_type_text(part)}, op {part.op or "choose"}'
                      for number, part in enumerate(parts, start=1))
    return prompts.fill("understand_parts_block", count=str(len(parts)), parts=lines)


def in_order(reading: Understanding, parts: Sequence[ProgramPart]) -> bool:
    """True when `reading` has as many parts as the program's and each certain op of the program is the op of the
    model's part at the same place (decision of 30.11.2026); an open op of the program, or one the model chose in
    phase 3, is never compared."""
    return len(reading.parts) == len(parts) and all(
        not part.op or part.op_by_model or model.op == part.op
        for model, part in zip(reading.parts, parts, strict=True))


def type_parts(reading: Understanding, parts: Sequence[ProgramPart]) -> Understanding:
    """A `reading` in order with the program's `parts`, each part with the type of the program's part at its place when
    a rule gave that type (an untyped part gives none). The whole answer takes the type of the typed parts when they
    all agree, else keeps the model's; the decimals are the program's when it found them, else the model's."""
    found = tuple(replace(model, answer_type=part.answer_type) if part.typed else model
                  for model, part in zip(reading.parts, parts, strict=True))
    types = {part.answer_type for part in parts if part.typed}
    decimals = max((part.decimals for part in parts if part.decimals is not None), default=reading.decimals)
    return Understanding(found, types.pop() if len(types) == 1 else reading.answer_type, decimals)


def prepare_understanding(question: Question, lexicon: Lexicon, answering: AnsweringSettings, prompts: Prompts,
                          server: ModelServer, budget: QuestionBudget, *, room: Callable[[int], int | None],
                          notes: str, packing: PackingSettings, log: RunLog | None = None,
                          sleep: Callable[[float], None] = time.sleep,
                          ) -> tuple[str, Callable[[Understanding | None], Understanding | None] | None,
                                     PartsCounters, dict[str, object]]:
    """Phases 2 and 3 before the understanding call: its notes with the block of the program's parts, and what
    settles its reading against those parts (None, and the notes as they were, without parts), with the counters and
    the trace of the phases. The program never pours its parts into the reading (reviews 1 and 2 of phases 2-3;
    decision of 30.11.2026): a reading in order with the parts (in_order) takes the program's types by place; any
    other is marked p23_mismatch and the understanding call is asked once more, and only once, with the parts as
    mandatory, within the budget; its reply is taken only when it is in order; otherwise the model's original
    reading stays untouched. The trace's "path" names which of the three it took: order, again or model."""
    limits = PartsLimits(answering.program_parts_attempts, answering.program_parts_max_tokens,
                         answering.program_parts_max_candidates)
    parts, counters, trace = read_parts(
        question, lexicon, PartWords.from_settings(answering), prompts, server, budget, room=room, limits=limits,
        packing=packing, log=log, sleep=sleep)
    if parts is None:
        return notes, None, counters, trace
    notes = "\n".join(item for item in (notes, parts_block(parts, prompts)) if item)

    def again() -> Understanding | None:
        """The understanding call once more, with the parts as mandatory, when it fits the budget."""
        second, found = ask_understanding(
            question, lexicon, prompts, server, budget, cap=lambda: room(answering.understand_max_tokens), attempts=1,
            notes=f"{notes}\n{prompts.fill('understand_parts_again', count=str(len(parts)))}", packing=packing,
            log=log, sleep=sleep)
        counters.p23_again_calls = found.calls
        aligned = second is not None and in_order(second, parts)
        trace["again"] = {"aligned": aligned, "failures": found.failures,
                          "model_parts": None if second is None else len(second.parts)}
        return type_parts(second, parts) if second is not None and aligned else None

    def finish(reading: Understanding | None) -> Understanding | None:
        """The reading the path gives, with the path in the trace: in order, the reply again, or the model's own."""
        trace["path"] = PATH_MODEL
        if reading is None:
            return None
        if in_order(reading, parts):
            trace["path"] = PATH_ORDER
            return type_parts(reading, parts)
        counters.p23_mismatch = 1
        trace["mismatch"] = {"model_parts": len(reading.parts), "model_ops": [part.op for part in reading.parts]}
        taken = again()
        if taken is None:
            return reading
        trace["path"] = PATH_AGAIN
        return taken

    return notes, finish, counters, trace
