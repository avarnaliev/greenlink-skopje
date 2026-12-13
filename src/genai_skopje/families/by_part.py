"""The answer of a family with a menu of kinds, part by part (skeleton v2, 30.11.2026, experiment).

The Question is split into parts (parts.py). One call chooses, for every part, at most family_kinds_per_part kinds of
the provider's menu (or GUIDE_ONLY); a part without a usable choice takes the kinds whose description shares most
words with it, with no model. For each part the provider computes the facts of its kinds (at most family_part_facts),
the facts get labels F1, F2, ... that are unique across the parts, and one short call per part writes its answer from
that small sheet. The program joins the answers and writes the evidence lines from the facts the parts named. Every call
is within family_max_calls of the question and outside the fallback's reserve; a part without budget is left out, and
no part answered is a fallback to the old way, as for the one-sheet path (answer.py).
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.answering.loop import Asking, Outcome
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.postprocess import clean_answer, cut_at_word
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.budget import QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.families.answer import (ANSWER_SCHEMA, NO_ANSWER, _STOPS, _Ask, _capper, _counters, _Fallback,
                                          _guide_text, _hash, _Path, _read_answer, _used_by_value, evidence_lines)
from genai_skopje.families.parts import sentences, split_parts
from genai_skopje.families.provider import GUIDE_ONLY, FamilyAsk, Kind, Menu
from genai_skopje.families.sheet import Sheet
from genai_skopje.gtfs.facts import Fact
from genai_skopje.locators import Description, Line, Lines, Page, PageLine, PageLines, Section
from genai_skopje.model.server import ModelServer
from genai_skopje.packing import Packed, evidence_lines as pack_evidence_lines

_WORD = re.compile(r"[^\W_]+")
_COUNTER = re.compile(r"p(\d+)_(.+)")
_GUIDE_MENU_LINE = f"{GUIDE_ONLY}: the part needs only an interpretation from the reading guide"
# The labels of the pack that are a passage of text: a guide section (G<n>) or a piece of a document (E<n>) that sits at
# a line, a section or a page; rows, cells and tables of sheets are not.
_TEXT_LABEL = re.compile(r"[EG]\d+")
_TEXT_PLACES = (Line, Lines, Section, Page, PageLine, PageLines, Description)
_SENTENCES = re.compile(r"(?<=[.!?;])\s+|;\s*|\n+")
_MIN_STEM_CHARS = 4
NO_FACTS = "no_facts"


def kinds_schema(ids: Sequence[str], per_part: int) -> dict:
    """The closed JSON of the choice: for each part, ids of the menu (or GUIDE_ONLY), at most `per_part`."""
    return {"type": "object",
            "properties": {"parts": {"type": "array", "items": {
                "type": "object",
                "properties": {"part": {"type": "integer"},
                               "kinds": {"type": "array", "maxItems": per_part,
                                         "items": {"type": "string", "enum": [*ids, GUIDE_ONLY]}}},
                "required": ["part", "kinds"], "additionalProperties": False}}},
            "required": ["parts"], "additionalProperties": False}


def _words(text: str, stop_words: Sequence[str]) -> set[str]:
    """The words of a text in lower case, without the stop words; a plural "s" is cut from a longer word."""
    found = set()
    for word in _WORD.findall(text.lower()):
        if word in stop_words:
            continue
        found.add(word[:-1] if len(word) > _MIN_STEM_CHARS and word.endswith("s") else word)
    return found


def _base_word(word: str, irregular: Mapping[str, str]) -> str:
    """A word in its simple base form: an irregular plural put back, "-ies" to "-y", "-es" after s, x, z, ch or sh cut,
    else a plural "-s" cut (not from a word of up to four letters, nor from "-ss")."""
    if word in irregular:
        return irregular[word]
    if len(word) > _MIN_STEM_CHARS and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > _MIN_STEM_CHARS and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > _MIN_STEM_CHARS and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _base_words(text: str, stop_words: Sequence[str], irregular: Sequence[str]) -> set[str]:
    """The words of a text in their base form, without the stop words; `irregular` are "plural:singular" pairs."""
    pairs = dict(item.split(":", 1) for item in irregular if ":" in item)
    return {_base_word(word, pairs) for word in _WORD.findall(text.lower()) if word not in stop_words}


def rank_kinds(part: str, menu: Sequence[Kind], limit: int, stop_words: Sequence[str]) -> list[str]:
    """The `limit` kinds whose description shares most words with the part, no model: the menu's order settles a tie."""
    wanted = _words(part, stop_words)
    scores = [(-len(wanted & _words(kind.description, stop_words)), place, kind.id)
              for place, kind in enumerate(menu)]
    return [kind_id for _, _, kind_id in sorted(scores)[:limit]]


def read_choice(raw: str, ids: Sequence[str], parts: int, per_part: int) -> dict[int, list[str]]:
    """The choice of the model by part number: the known ids only, the first `per_part`; GUIDE_ONLY alone only when no
    kind is chosen with it. A part without a valid id is left out; no part with one is an error to repair."""
    entries = read_json(raw).get("parts")
    if not isinstance(entries, list):
        raise OutputError("no_parts")
    found: dict[int, list[str]] = {}
    for entry in entries:
        number = entry.get("part") if isinstance(entry, dict) else None
        kinds = entry.get("kinds") if isinstance(entry, dict) else None
        if isinstance(number, bool) or not isinstance(number, int) or not 1 <= number <= parts or number in found:
            continue
        valid = [item for item in dict.fromkeys(kinds if isinstance(kinds, list) else [])
                 if isinstance(item, str) and (item in ids or item == GUIDE_ONLY)]
        chosen = [item for item in valid if item != GUIDE_ONLY][:per_part] or valid[:1]
        if chosen:
            found[number] = chosen
    if not found:
        raise OutputError("no_kinds")
    return found


def _menu_text(menu: Sequence[Kind]) -> str:
    return "\n".join([*(f"{kind.id}: {' '.join(kind.description.split())}" for kind in menu), _GUIDE_MENU_LINE])


def sure_kinds_of(recognized: Menu, parts: Sequence[str], ids: Sequence[str]) -> list[list[str]]:
    """The kinds the provider is sure of for each part (optional `sure_kinds`), the known ids only, once each."""
    sure = getattr(recognized, "sure_kinds", None)
    if sure is None:
        return [[] for _ in parts]
    return [[item for item in dict.fromkeys(sure(text) or []) if item in ids] for text in parts]


def reserve_kinds_of(recognized: Menu, text: str) -> list[str]:
    """The sure kinds of a part the provider holds only as a reserve (optional `reserve_kinds`): they never make a part
    sure for the program with family_program_sure_only."""
    reserve = getattr(recognized, "reserve_kinds", None)
    return list(reserve(text) or []) if reserve is not None else []


def _sure_for_program(recognized: Menu, parts: Sequence[str], ids: Sequence[str]) -> list[list[str]]:
    """The sure kinds of each part for the program with family_program_sure_only: those of `sure_kinds_of` without the
    reserve kinds of the provider."""
    return [[kind for kind in kinds if kind not in reserve_kinds_of(recognized, text)]
            for text, kinds in zip(parts, sure_kinds_of(recognized, parts, ids))]


def choose_kinds(parts: Sequence[str], context: str, menu: Sequence[Kind], server: ModelServer,
                 budget: QuestionBudget, settings: RunSettings, prompts: Prompts, log: RunLog | None,
                 sleep: Callable[[float], None], calls0: int, sure: Sequence[Sequence[str]] = (),
                 use_model: bool = True, model_first: bool = False,
                 picked: dict[int, list[str]] | None = None) -> tuple[list[list[str]], bool]:
    """The kinds of every part, and whether any part took the kinds by words: the kinds the program is sure of first,
    then call 1, else the ranking by words (only for a part without a sure kind); with `use_model` False there is no
    call 1. With `model_first` the kinds of call 1 come before the sure kinds (which stay as a reserve). `picked`, when
    given, is filled with the choice of call 1 by part number, as the model made it."""
    answering = settings.answering
    ids = [kind.id for kind in menu]
    sure = list(sure) or [[] for _ in parts]
    covered = all(sure) and not answering.family_kinds_call_when_sure
    reply: dict[int, list[str]] = {}
    if menu and not covered and use_model:
        prompt = prompts.fill("family_kinds", parts="\n".join(f"{number}. {text}" for number, text in enumerate(parts, 1)),
                              context=context.strip() or EMPTY, menu=_menu_text(menu),
                              most=str(answering.family_kinds_per_part))
        # The call leaves a call for every part.
        cap = _capper(budget, settings, answering.family_kinds_max_tokens, calls0,
                      max(answering.family_max_calls - len(parts), 0))
        asking = Asking(server, budget, settings, prompts, log, sleep, system="family_kinds_system")
        try:
            reply = asking.ask(prompt, kinds_schema(ids, answering.family_kinds_per_part),
                               read=lambda raw: read_choice(raw, ids, len(parts), answering.family_kinds_per_part),
                               cap=cap, think=False, stage="family_kinds") or {}
        except tuple(kind for kind, _ in _STOPS):
            reply = {}
    chosen: list[list[str]] = []
    fell_back = False
    limit = answering.family_kinds_per_part + answering.family_sure_extra
    for number, text in enumerate(parts, 1):
        sure_here = sure[number - 1]
        if number in reply:
            if picked is not None:
                picked[number] = list(reply[number])
            # A choice of the guide alone gives way to the kinds the program is sure of.
            model = [item for item in reply[number] if item != GUIDE_ONLY] if sure_here else reply[number]
        elif sure_here or covered:
            model = []
        else:
            fell_back = fell_back or bool(menu)
            model = rank_kinds(text, menu, answering.family_kinds_per_part, answering.family_stop_words)
        if sure_here:
            order = [*model, *sure_here] if model_first else [*sure_here, *model]
            chosen.append(list(dict.fromkeys(order))[:limit])
        else:
            chosen.append(model)
    return chosen, fell_back


def is_yes_no(text: str, words: Sequence[str]) -> bool:
    """Whether the first word of a part (lower case, after leading punctuation and spaces) is one of the words."""
    found = re.match(r"[\W_]*([^\W\d_]+)", text)
    return found is not None and found.group(1).lower() in {word.lower() for word in words}


def shorten_answer(text: str, max_chars: int, abbreviations: Sequence[str] = ()) -> str:
    """The answer cut to whole sentences: the first always, then each next one only while the whole stays within
    `max_chars`; a sentence is never cut inside ("3.5" and the abbreviations do not end one)."""
    found = sentences(text, abbreviations)
    kept = found[:1]
    for sentence in found[1:]:
        if len(" ".join([*kept, sentence])) > max_chars:
            break
        kept.append(sentence)
    return " ".join(kept)


def _key(fact: Fact) -> tuple:
    return ("sentence", fact.sentence) if fact.sentence else ("value", fact.name, fact.value)


def part_facts(recognized: Menu, text: str, kinds: Sequence[str], ask: FamilyAsk, answering: AnsweringSettings,
               origin: dict[tuple, str] | None = None) -> list[Fact]:
    """The facts of a part by turns: the first fact of each chosen kind (in the order of the kinds), then the second of
    each, and so on, without repeats, at most family_part_facts; none for GUIDE_ONLY. The kinds the program is sure of
    (`sure_kinds`) go first and by turns among themselves; the others only fill the room that is left. The facts are
    collected up to family_part_pool; when the provider sets `rerank_by_words` they are put in the order of the words
    they share with the part (a tie keeps the order they came in); otherwise the order of the provider stays. The
    first family_part_facts stay."""
    if GUIDE_ONLY in kinds:
        return []
    sure_of = getattr(recognized, "sure_kinds", None)
    sure = [kind for kind in kinds if kind in (sure_of(text) or [])] if sure_of is not None else []
    pool = max(answering.family_part_pool, answering.family_part_facts)
    found: list[Fact] = []
    seen: set[tuple] = set()
    for group in (sure, [kind for kind in kinds if kind not in sure]):
        if len(found) >= pool or not group:
            continue
        by_kind = [recognized.facts_for(kind, text, ask, pool) for kind in group]
        if origin is not None:
            for kind, facts in zip(group, by_kind):
                for fact in facts:
                    origin.setdefault(_key(fact), kind)
        for turn in range(max(map(len, by_kind), default=0)):
            for facts in by_kind:
                if turn < len(facts) and _key(facts[turn]) not in seen:
                    seen.add(_key(facts[turn]))
                    found.append(facts[turn])
        found = found[:pool]
    if not getattr(recognized, "rerank_by_words", False):
        return found[:answering.family_part_facts]
    stops, irregular = answering.family_stop_words, answering.family_irregular_plurals
    wanted = _base_words(text, stops, irregular)
    found.sort(key=lambda fact: -len(wanted & _base_words(fact.sentence or f"{fact.name} {fact.value}", stops,
                                                         irregular)))
    return found[:answering.family_part_facts]


def part_facts_retried(recognized: Menu, text: str, kinds: Sequence[str], ask: FamilyAsk, answering: AnsweringSettings,
                       origin: dict[tuple, str] | None = None) -> tuple[list[Fact], list[str]]:
    """The facts of a part and the kinds that were tried after the chosen ones had none: by the ranking of the words,
    those not yet tried, at most family_empty_retry_kinds, until a fact comes. None for GUIDE_ONLY."""
    facts = part_facts(recognized, text, kinds, ask, answering, origin)
    tried: list[str] = []
    if facts or GUIDE_ONLY in kinds:
        return facts, tried
    menu = [kind for kind in recognized.kinds() if kind.id != GUIDE_ONLY]
    for kind in rank_kinds(text, menu, len(menu), answering.family_stop_words):
        if kind in kinds:
            continue
        if len(tried) >= answering.family_empty_retry_kinds:
            break
        tried.append(kind)
        facts = part_facts(recognized, text, [kind], ask, answering)
        if facts:
            break
    return facts, tried


def guide_lines(part: str, packed: object, answering: AnsweringSettings) -> list[tuple[str, str]]:
    """The sentences of the reading guide and of the other text passages of the question (labels G<n> and E<n> of the
    pack, the guides first) for a part: of all of them the
    family_guide_sentences that share most words with the part (the shorter first among equals, then the order of the
    guide), each cut at family_guide_sentence_chars; none without a shared word."""
    labels = getattr(packed, "labels", None) or {}
    stops, irregular = answering.family_stop_words, answering.family_irregular_plurals
    wanted = _base_words(part, stops, irregular)
    found: list[tuple[int, int, int, str, str]] = []
    sections = sorted((item for key, item in labels.items() if _TEXT_LABEL.fullmatch(key)
                       and (key[0] == "G" or isinstance(item.locator, _TEXT_PLACES))),
                      key=lambda item: (item.label[0] != "G", int(item.label[1:])))
    for section in sections:
        for sentence in _SENTENCES.split(section.text):
            sentence = " ".join(sentence.split())
            score = len(wanted & _base_words(sentence, stops, irregular))
            if score:
                found.append((-score, len(sentence), len(found), section.label, sentence))
    found.sort()
    return [(label, cut_at_word(sentence, answering.family_guide_sentence_chars))
            for _, _, _, label, sentence in found[:answering.family_guide_sentences]]


def _sheet_of(fact_lines: Sequence[str], guide: Sequence[tuple[str, str]]) -> str:
    """The sheet of a part: its fact lines, then its guide lines."""
    return _sheet_text([*fact_lines, *(f"{label} Guide: {sentence}" for label, sentence in guide)])


def _lines(facts: Sequence[Fact], before: int) -> list[str]:
    """The sheet lines of facts that follow `before` facts: the labels go on across the parts."""
    return [fact.render(f"F{before + number}") for number, fact in enumerate(facts, 1)]


def _sheet_text(lines: Sequence[str]) -> str:
    return "\n".join(lines) or EMPTY


def kinds_by_part(codes: Sequence[str]) -> list[list[str]]:
    """The kinds of each part from the counter family_kinds (p1_<kind>, p2_guide, ...), in the order of the parts."""
    found: dict[int, list[str]] = {}
    for code in codes:
        match = _COUNTER.fullmatch(code)
        if match is not None:
            found.setdefault(int(match[1]), []).append(match[2])
    return [found[number] for number in sorted(found)]


def rebuild_part_sheets(recognized: Menu, question: Question, kinds_by_part: Sequence[Sequence[str]],
                        settings: RunSettings, ask: FamilyAsk, packed: object = None) -> list[str]:
    """The sheet each part gave the model, computed again with no model from the kinds of the counters: the same
    labels, lines and order (EMPTY for a part with no fact). For a run where no trace may be written."""
    answering = settings.answering
    parts = split_parts(question.question, answering.family_parts_max, answering.family_abbreviations)
    sheets: list[str] = []
    count = 0
    for text, kinds in zip(parts, kinds_by_part):
        facts, _ = part_facts_retried(recognized, text, kinds, ask, answering)
        sheets.append(_sheet_of(_lines(facts, count), guide_lines(text, packed, answering)))
        count += len(facts)
    return sheets


@dataclass
class _Done:
    """A part that was answered: its raw answer, the places of its facts in the whole sheet, and the labels it named."""
    answer: str
    first: int
    stop: int
    cited: list[object]
    guide: list[tuple[str, str]] = field(default_factory=list)


def _without_guide_labels(answer: str, guide: Sequence[tuple[str, str]]) -> str:
    """The answer without the labels of the guide lines of its part (they belong to "facts", never to the text)."""
    for label, _ in guide:
        answer = re.sub(rf"\s*[(\[]\s*{label}\s*[)\]]|(?<![\w.]){label}(?!\w)", "", answer)
    return answer


def _norm(sentence: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", "", sentence.lower()).split())


def _has_value(sentence: str, value: str) -> bool:
    return re.search(rf"(?<![\w.]){re.escape(value)}(?![\w]|\.\d)", sentence) is not None


def _main_value(facts: Sequence[Fact]) -> str | None:
    """The main fact of a part, its first: its value as text, None when it has none or the value is no plain one."""
    if not facts or facts[0].value is None or isinstance(facts[0].value, bool):
        return None
    return str(facts[0].value)


def _one_answer_each(texts: Sequence[str], parts: Sequence[_Done], listed: Sequence[Fact]) -> list[str]:
    """The answers with the sentences that do not belong left out: one already written (the same in lower case without
    punctuation), and one that holds the main fact of another part when no fact of its own part has that value. A part
    never loses its whole answer."""
    facts = [listed[part.first:part.stop] for part in parts]
    mains = [_main_value(item) for item in facts]
    values = [{str(fact.value) for fact in item} for item in facts]
    seen: set[str] = set()
    joined: list[str] = []
    for number, text in enumerate(texts):
        sentences = [item for item in re.split(r"(?<=[.!?])\s+", text) if item]
        others = [value for other, value in enumerate(mains) if other != number and value is not None
                  and value not in values[number]]
        kept = [item for item in sentences
                if _norm(item) not in seen and not any(_has_value(item, value) for value in others)]
        kept = kept or sentences
        seen.update(_norm(item) for item in kept)
        joined.append(" ".join(kept))
    return joined


_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december")
_NO_PATH = ("no path", "no route", "not possible", "cannot")


def _plain(text: str) -> str:
    """Lower case, no comma inside a number."""
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def _forms(key: str) -> list[str]:
    """The ways a key value may be written: a date as 2026-04-05, 20260405, 5 april or april 5 (also with the short name
    of the month), a time with seconds also without them, "no path" as a few other words."""
    key = _plain(key.strip())
    date = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", key)
    if date is not None and 1 <= int(date[2]) <= len(_MONTHS):
        month, day = _MONTHS[int(date[2]) - 1], str(int(date[3]))
        return [key, key.replace("-", ""), *(f"{day} {name}" for name in (month, month[:3])),
                *(f"{name} {day}" for name in (month, month[:3]))]
    if re.fullmatch(r"\d{2}:\d{2}:\d{2}", key):
        return [key, key[:5]]
    return list(_NO_PATH) if key == "no path" else [key]


def value_in_answer(answer: str, key: str) -> bool:
    """Whether a key value is written in the answer, in one of its forms and as a whole word or number."""
    text = _plain(answer)
    return any(re.search(rf"(?<![\w.:-]){re.escape(form)}(?![\w]|\.\d|:\d|-\d)", text) for form in _forms(key))


_NUMBER = re.compile(r"(?<![\w.:-])\d+(?:\.\d+)?(?![\w]|\.\d|:\d|-\d)")


def _numbers(text: str) -> set[str]:
    """The numbers written in a text, as plain digits: integers and decimals, thousands commas dropped; dates and
    times are not numbers."""
    return set(_NUMBER.findall(_plain(text)))


def _lacking_keys(fact: Fact, answer: str) -> list[str]:
    """The key values of a fact that the answer does not write."""
    return [key for key in fact.keys if not value_in_answer(answer, key)]


def _only_numbers(keys: Sequence[str]) -> bool:
    """Whether there are keys and every one of them is a number."""
    return bool(keys) and all(_NUMBER.fullmatch(_plain(key.strip())) for key in keys)


def _lacking(recognized: Menu, text: str, facts: Sequence[Fact], origin: Mapping[tuple, str], answer: str,
             top: bool = False, need: str = "any") -> list[int]:
    """The places in `facts` of the first fact of each sure kind of the part that has key values of which the answer
    lacks at least one; with `top` only the first fact of the sheet is looked at, of whatever kind, and it is lacking
    when the answer has none of its key values or no digit; with `need` "all" it is lacking when the answer lacks at
    least one of its key values."""
    if top:
        first = facts[0] if facts else None
        if need == "all":
            missing = first is not None and first.keys and first.sentence and not all(
                value_in_answer(answer, key) for key in first.keys)
            return [0] if missing else []
        # Replaced only when the answer holds none of its key values, or no digit at all when the keys have one.
        missing = first is not None and first.keys and first.sentence and (
            not any(value_in_answer(answer, key) for key in first.keys)
            or (re.search(r"\d", answer) is None and any(re.search(r"\d", key) for key in first.keys)))
        return [0] if missing else []
    sure_of = getattr(recognized, "sure_kinds", None)
    sure = set(sure_of(text) or []) if sure_of is not None else set()
    seen: set[str] = set()
    found: list[int] = []
    for place, fact in enumerate(facts):
        kind = origin.get(_key(fact))
        if kind not in sure or kind in seen:
            continue
        seen.add(kind)
        if fact.keys and fact.sentence and not all(value_in_answer(answer, key) for key in fact.keys):
            found.append(place)
    return found


def _part_cap(budget: QuestionBudget, settings: RunSettings, calls0: int, later: int) -> Callable[[], int | None]:
    """The room of a part's call: the first call of a part may use any call left of the path; its repairs leave a call
    for every part still to come."""
    answering = settings.answering
    base = _capper(budget, settings, answering.family_part_max_tokens, calls0, answering.family_max_calls)
    first = budget.calls

    def cap() -> int | None:
        if budget.calls > first and budget.calls - calls0 >= answering.family_max_calls - later:
            return None
        return base()

    return cap


class _NoAsk:
    """The FamilyAsk of the program mode: it never calls the model; it holds the run's prompts, as providers read them."""

    def __init__(self, prompts: Prompts) -> None:
        self.prompts = prompts

    def __call__(self, system: str, prompt: str, schema: dict, max_tokens: int) -> None:
        return None


def _select_differs(picked: Mapping[int, Sequence[str]], sure: Sequence[Sequence[str]]) -> int:
    """The number of parts with a sure kind where the first kind the model chose (the guide aside) is not the first
    sure kind."""
    count = 0
    for number, kinds in picked.items():
        own = [kind for kind in kinds if kind != GUIDE_ONLY]
        if own and sure[number - 1] and own[0] != sure[number - 1][0]:
            count += 1
    return count


def _facts_of(recognized: Menu, text: str, kinds: Sequence[str], lead: str | None, ask: FamilyAsk,
              answering: AnsweringSettings) -> list[Fact]:
    """The facts of a part for the program: those of `kinds`; with a `lead` kind in them, its facts come first (the sure
    kinds stay behind it as a reserve), the whole cut at family_part_facts."""
    facts = _program_facts(recognized, text, kinds, ask, answering)
    if lead is None or lead not in kinds:
        return facts
    first = part_facts(recognized, text, [lead], ask, answering)
    seen = {_key(fact) for fact in first}
    return [*first, *(fact for fact in facts if _key(fact) not in seen)][:answering.family_part_facts]


def _program_facts(recognized: Menu, text: str, kinds: Sequence[str], ask: FamilyAsk,
                   answering: AnsweringSettings) -> list[Fact]:
    """The facts of a part for the program: with family_program_sure_only only those of `kinds` (no retry into kinds the
    ranking by words finds), else as `part_facts_retried` gives them."""
    if answering.family_program_sure_only:
        return part_facts(recognized, text, kinds, ask, answering)
    return part_facts_retried(recognized, text, kinds, ask, answering)[0]


def _refusal(text: str, answering: AnsweringSettings) -> str | None:
    """Why the program's answer is not used: "too_long" over family_program_max_chars (when above 0), "cut" when its last
    word (the last run of letters and digits; every other character after it is ignored) is one of
    family_program_cut_words, compared in lower case; else None."""
    if answering.family_program_max_chars and len(text) > answering.family_program_max_chars:
        return "too_long"
    words = _WORD.findall(text)
    if words and words[-1].lower() in {word.lower() for word in answering.family_program_cut_words}:
        return "cut"
    return None


def _by_program(recognized: Menu, parts: Sequence[str], packed: Packed, server: ModelServer, budget: QuestionBudget,
                settings: RunSettings, prompts: Prompts, path: _Path, context: str = "", log: RunLog | None = None,
                sleep: Callable[[float], None] = lambda seconds: None,
                select: bool = False) -> Outcome | str | None:
    """The answer the program writes from the first fact of each part (1.12.2026, experiment), with no model call to
    write: the sentences of the first facts in the order of the parts, the evidence of those facts. None when a part has
    no first fact with a sentence (or the text is empty): the question goes the model way. With `select` the kinds of the
    parts are chosen by the model as the model way does (one call); a part whose chosen kinds give no first fact with a
    sentence takes the kinds of the program. The reason (see `_refusal`; "no_sure_kind" with family_program_sure_only
    when a part has no sure kind) instead of the answer when the answer is refused."""
    answering = settings.answering
    menu = [kind for kind in recognized.kinds() if kind.id != GUIDE_ONLY]
    ids = [kind.id for kind in menu]
    sure = (_sure_for_program if answering.family_program_sure_only else sure_kinds_of)(recognized, parts, ids)
    if answering.family_program_sure_only and not all(sure):
        # A part without a sure kind: the program does not write, and the model is not asked for kinds either.
        return "no_sure_kind"
    program_kinds, program_fell_back = choose_kinds(parts, "", menu, server, budget, settings, prompts, None,
                                                    lambda seconds: None, path.calls0, sure, use_model=False)
    chosen, fell_back = program_kinds, program_fell_back
    picked: dict[int, list[str]] = {}
    if select:
        chosen, fell_back = choose_kinds(parts, context, menu, server, budget, settings, prompts, log, sleep,
                                         path.calls0, sure, model_first=answering.family_select_model_first,
                                         picked=picked)
    no_ask = _NoAsk(prompts)
    # The kinds the program writes from: with family_program_sure_only the model's choice only orders the sure kinds.
    writing = [[kind for kind in kinds if kind in sure[number]] if answering.family_program_sure_only else kinds
               for number, kinds in enumerate(chosen)]

    def lead(number: int) -> str | None:
        # With model_first the first kind the model chose leads the facts of its part, whatever the sure kinds are
        # (with family_program_sure_only the first SURE kind of the choice leads: a lead that is not sure would be
        # ignored by `_facts_of` and nothing would lead).
        own = [kind for kind in picked.get(number, []) if kind != GUIDE_ONLY]
        if answering.family_program_sure_only:
            own = [kind for kind in own if kind in sure[number - 1]]
        return own[0] if answering.family_select_model_first and own else None

    listed: list[Fact] = []
    firsts: list[int] = []
    used_program_kinds = False
    for number, text in enumerate(parts):
        facts = _facts_of(recognized, text, writing[number], lead(number + 1), no_ask, answering)
        if select and (not facts or not facts[0].sentence) and writing[number] != program_kinds[number]:
            used_program_kinds = True
            chosen[number] = writing[number] = program_kinds[number]
            facts = _program_facts(recognized, text, chosen[number], no_ask, answering)
        if not facts or not facts[0].sentence:
            return None
        firsts.append(len(listed))
        listed.extend(facts)
    sentences_ = list(dict.fromkeys(listed[place].sentence for place in firsts))
    # Each sentence alone, as the model path cleans a part answer, so that no later part is cut away.
    cleaned = [clean_answer(sentence, answering.max_answer_chars) for sentence in sentences_]
    if any(item is None or not re.search(r"\w", item) for item in cleaned):
        return None
    text = " ".join(item for item in cleaned if item)
    refused = _refusal(text, answering)
    if refused is not None:
        return refused
    whole = Sheet(tuple(listed), tuple(_lines(listed, 0)), 0)
    path.listed = whole.labels()
    path.cited = [path.listed[place] for place in firsts]
    evidence = evidence_lines(whole, firsts, recognized, claim_chars=answering.max_claim_chars,
                              max_lines=answering.max_citations, refs_per_fact=answering.family_refs_per_fact,
                              rows_first=True)
    mark = ("select_program_kinds" if used_program_kinds else "select") if select else "program"
    path.extra = {"answer_mode": mark}
    counters = _counters(path, budget, True) | {
        "family_facts": len(listed), "family_cited": len(firsts), "family_parts": len(parts),
        "family_parts_omitted": 0, "family_kinds": [f"p{number}_{kind}" for number, kinds in enumerate(writing, 1)
                                                    for kind in kinds],
        "family_kinds_fallback": int(fell_back), "family_answer_mode": [mark]}
    if select:
        counters = counters | {"family_select_differs": _select_differs(picked, sure)}
    return Outcome(text, evidence, "ok", counters, {f"{path.name}_sheet": _hash("\n".join(whole.lines))})


def answer_by_parts(recognized: Menu, question: Question, packed: Packed, ask: _Ask, server: ModelServer,
                    budget: QuestionBudget, settings: RunSettings, prompts: Prompts, log: RunLog | None,
                    sleep: Callable[[float], None], path: _Path,
                    renew: Callable[[], Menu] | None = None) -> Outcome:
    """The outcome of a family with a menu, or `_Fallback` with the reason. `renew` gives a freshly recognised object:
    the model way after a program attempt runs on it, so that nothing the program attempt cached is seen."""
    answering = settings.answering
    parts = split_parts(question.question, answering.family_parts_max, answering.family_abbreviations)
    if not parts:
        raise _Fallback(NO_ANSWER)
    mode = ""
    refused: str | None = None
    if answering.family_answer_mode in ("program", "select"):
        listed_in = answering.family_answer_program_providers
        if listed_in and path.name not in listed_in and getattr(recognized, "program_name", "") not in listed_in:
            mode = "model_listed_out"
        else:
            program = _by_program(recognized, parts, packed, server, budget, settings, prompts, path, question.context,
                                  log, sleep, select=answering.family_answer_mode == "select")
            if isinstance(program, Outcome):
                return program
            mode = "model_fallback"
            refused = program
            if renew is not None:
                recognized = renew()
    menu = [kind for kind in recognized.kinds() if kind.id != GUIDE_ONLY]
    chosen, fell_back = choose_kinds(parts, question.context, menu, server, budget, settings, prompts, log, sleep,
                                     path.calls0, sure_kinds_of(recognized, parts, [kind.id for kind in menu]))
    guide = _guide_text(packed, answering.family_guide_max_chars)
    asking = Asking(server, budget, settings, prompts, log, sleep, system="family_part_system")
    listed: list[Fact] = []
    lines: list[str] = []
    done: list[_Done] = []
    traced: list[dict[str, object]] = []
    path.extra = {"parts": traced, **({"answer_mode": mode} if mode else {})}
    no_facts = guarded = skipped_parts = yes_no_parts = 0
    for index, text in enumerate(parts):
        later = len(parts) - index - 1
        ask.reserve = later + 1
        cap = _part_cap(budget, settings, path.calls0, later)
        if cap() is None:
            continue
        origin: dict[tuple, str] = {}
        facts, retried = part_facts_retried(recognized, text, chosen[index], ask, answering, origin)
        first = len(listed)
        listed.extend(facts)
        lines.extend(_lines(facts, first))
        guide_here = guide_lines(text, packed, answering)
        sheet = _sheet_of(lines[first:], guide_here)
        record: dict[str, object] = {"part": text, "kinds": list(chosen[index]), "retried": retried, "sheet": sheet}
        traced.append(record)
        if not facts and GUIDE_ONLY not in chosen[index]:
            # No fact, so nothing to answer from: the model is not asked (it would make an answer up).
            no_facts += 1
            record["answer"] = answering.family_no_facts_answer
            done.append(_Done(answering.family_no_facts_answer, first, first, []))
            continue
        notes = [recognized.notes.strip()]
        if answering.family_short_answer:
            notes.append(answering.family_short_note.strip())
        if answering.family_yes_no_first and is_yes_no(text, answering.family_yes_no_words):
            notes.append(answering.family_yes_no_note.strip())
            yes_no_parts += 1
        prompt = prompts.fill("family_part", question=question.question.strip() or EMPTY, part=text,
                              context=question.context.strip() or EMPTY, guide=guide,
                              notes="\n".join(note for note in notes if note) or EMPTY, sheet=sheet)
        try:
            reply = asking.ask(prompt, ANSWER_SCHEMA, read=_read_answer, cap=cap, think=answering.family_think,
                               stage="family_part", fallback_cap=cap)
        except tuple(kind for kind, _ in _STOPS):
            reply = None
        if reply is not None and answering.family_short_answer:
            reply = (shorten_answer(reply[0], answering.family_short_max_chars, answering.family_abbreviations),
                     reply[1])
        if reply is not None and answering.family_value_guard:
            lacking = _lacking(recognized, text, facts, origin, reply[0], answering.family_value_guard_top,
                               answering.family_value_guard_need)
            if lacking and answering.family_value_guard_skip_numbered:
                # The model gave a number of its own (not one of the part's text): the guard leaves a fact alone whose
                # lacking keys are all numbers.
                own = _numbers(reply[0]) - _numbers(text)
                skipped = [place for place in lacking if own and _only_numbers(_lacking_keys(facts[place], reply[0]))]
                lacking = [place for place in lacking if place not in skipped]
                if skipped:
                    skipped_parts += 1
                    record["guard_skipped"] = [f"F{first + place + 1}" for place in skipped]
            if lacking:
                labels = [f"F{first + place + 1}" for place in lacking]
                sentences = [facts[place].sentence for place in lacking]
                if answering.family_value_guard_mode == "value":
                    # Only the lacking key values, as one short clause; the labels are those of "append".
                    keys = list(dict.fromkeys(key for place in lacking for key in _lacking_keys(facts[place], reply[0])))
                    reply = (f"{reply[0]} ({'; '.join(keys)})", [*reply[1], *labels])
                elif answering.family_value_guard_mode == "append":
                    # The answer of the model stays (a guide sentence it named too); the sentences follow it.
                    reply = (" ".join([reply[0], *sentences]), [*reply[1], *labels])
                else:
                    said = {str(item).strip().strip("[]").strip().upper() for item in reply[1]}
                    documents = [item for item in guide_here if item[0] in said]
                    reply = (" ".join(sentences + [item[1] for item in documents]),
                             labels + [item[0] for item in documents])
                guarded += 1
        record["answer"] = None if reply is None else reply[0]
        record["named"] = None if reply is None else [str(item) for item in reply[1]]
        if reply is not None:
            done.append(_Done(reply[0], first, len(listed), reply[1], guide_here))
    if no_facts == len(parts):
        raise _Fallback(NO_FACTS)
    whole = Sheet(tuple(listed), tuple(lines), 0)
    path.listed = whole.labels()
    texts: list[str] = []
    answered: list[_Done] = []
    groups: list[int] = []
    guide_cited: list[tuple[str, str]] = []
    for part in done:
        cleaned = clean_answer(whole.unlabel(_without_guide_labels(part.answer, part.guide),
                                             answering.family_label_inline_chars), answering.max_answer_chars)
        if cleaned is None or not re.search(r"\w", cleaned):
            continue
        texts.append(cleaned)
        answered.append(part)
        inside = range(part.first, part.stop)
        said = {str(item).strip().strip("[]").strip().upper() for item in part.cited}
        named_guide = [item for item in part.guide if item[0] in said]
        if not named_guide and part.guide and part.stop == part.first:
            # A part with no fact of its own and no label named: the sentence that fits it best is its evidence.
            named_guide = part.guide[:1]
        guide_cited.extend(item for item in named_guide if item not in guide_cited)
        named = [item for item in whole.indexes(part.cited) if item in inside] or [
            item for item in _used_by_value(whole, cleaned) if item in inside] or (
                [] if named_guide else list(inside[:answering.family_evidence_fallback_facts]))
        groups.extend(item for item in named if item not in groups)
    if not texts:
        raise _Fallback(NO_ANSWER)
    texts = _one_answer_each(texts, answered, listed)
    path.cited = [whole.labels()[item] for item in groups] + [label for label, _ in guide_cited]
    evidence = evidence_lines(whole, groups, recognized, claim_chars=answering.max_claim_chars,
                              max_lines=answering.max_citations, refs_per_fact=answering.family_refs_per_fact,
                              rows_first=True)
    if guide_cited:
        found = pack_evidence_lines(guide_cited, packed, settings.packing).lines
        evidence = (*evidence, *(line for line in found if line not in evidence))[:answering.max_citations]
    codes = [f"p{number}_{kind}" for number, kinds in enumerate(chosen, 1) for kind in kinds]
    counters: Mapping[str, object] = _counters(path, budget, True) | {
        "family_facts": len(listed), "family_cited": len(groups), "family_parts": len(parts),
        "family_parts_omitted": len(parts) - len(texts), "family_kinds": codes,
        "family_kinds_fallback": int(fell_back)}
    if answering.family_value_guard:
        counters = counters | {"family_guarded": guarded}
    if answering.family_value_guard and answering.family_value_guard_skip_numbered:
        counters = counters | {"family_guard_skipped": skipped_parts}
    if answering.family_yes_no_first:
        counters = counters | {"family_yes_no_parts": yes_no_parts}
    if mode:
        counters = counters | {"family_answer_mode": [mode]}
    if refused:
        counters = counters | {"family_program_refused": [refused]}
    return Outcome(" ".join(texts), evidence, "ok", dict(counters), {f"{path.name}_sheet": _hash("\n".join(lines))})

