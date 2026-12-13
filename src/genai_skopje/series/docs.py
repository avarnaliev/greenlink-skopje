"""Facts from the documents that come with a period series: the data dictionary, the catalogue record and the guide.

Pure functions: callers pass page texts and parsed JSON. Nothing here knows a column title, a file name or a unit of a
particular dataset; titles, supplied file names and the part of the question come in as arguments. A fact says where
its sentence comes from and never adds a conclusion of its own; the only computation is the comparison of a number of
the part with a threshold quoted from a document (rule_facts).
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from urllib.parse import unquote

from genai_skopje.gtfs.facts import Fact, RowRef

MAX_SENTENCE = 300

_STOP = frozenset("""
about above after again against also among because been before being below between both cannot could does doing down
during each either else ever every from further have having here herein hers into itself just like made make many more
most much must never none once only other ours same shall should since some such than that their them then there
these they this those through thus under until upon very were what when where whether which while whom whose will with
within without would your yours
""".split())

_FUNCTION = frozenset("a an and are as at be but by for if in is it of on or per so than the to was were".split())

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD = re.compile(r"[A-Za-z]{4,}")
_NUMBER = r"\d[\d,]*(?:\.\d+)?"


@dataclass(frozen=True)
class DictEntry:
    """One column of a data dictionary: its title, the text up to the next title, the page it starts on."""
    title: str
    text: str
    page: int
    source: str

    @property
    def percent(self) -> bool:
        """True when the entry says the value is multiplied by 100 to get a percent."""
        text = self.text.lower()
        times_100 = re.search(r"(?:[x×*]\s*100\b|\b100\s*[x×*]|\btimes\s+100\b|\bmultipl\w*\s+by\s+100\b)", text)
        return bool(times_100 and re.search(r"percent|%", text))


@dataclass(frozen=True)
class Catalogue:
    """A catalogue record: title, notes and resources as (name, description, format, url)."""
    key: str
    title: str
    notes: str
    resources: tuple[tuple[str, str, str, str], ...]


# --- text helpers -------------------------------------------------------------------------------------------------

def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_END.split(_clean(text)) if s.strip()]


def _first_sentence(text: str) -> str:
    found = _sentences(text)
    return found[0] if found else ""


def _short(sentence: str) -> str:
    sentence = sentence.strip()
    return sentence if len(sentence) <= MAX_SENTENCE else sentence[:MAX_SENTENCE - 3].rstrip() + "..."


def _base(word: str) -> str:
    """Lower-case word with the plural removed: -ies -> -y, -es after s/x/z/ch/sh, -s but not -ss."""
    word = word.lower()
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("es") and re.search(r"(?:s|x|z|ch|sh)es$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _words(text: str) -> set[str]:
    return {_base(w) for w in _WORD.findall(text or "") if w.lower() not in _STOP and _base(w) not in _STOP}


def _number_value(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def _keys(sentence: str, *items: str) -> tuple[str, ...]:
    """Up to 4 distinct non-empty key values that occur literally in `sentence`."""
    return tuple(dict.fromkeys(item for item in items if item and item in sentence))[:4]


def _numbers(text: str) -> set[float]:
    found = set()
    for raw in re.findall(r"(?<![A-Za-z0-9.])" + _NUMBER + r"(?![A-Za-z0-9])", text or ""):
        value = _number_value(raw.rstrip(",."))
        if value is not None:
            found.add(value)
    return found


def _contains_phrase(text: str, phrase: str) -> bool:
    phrase = _clean(phrase)
    if not phrase:
        return False
    pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(p) for p in phrase.split(" ")) + r"(?![A-Za-z0-9])"
    return re.search(pattern, text, re.IGNORECASE) is not None


# --- dictionary and catalogue -------------------------------------------------------------------------------------

def read_dictionary(pdf_pages: Sequence[tuple[int, str]], titles: Sequence[str], source: str) -> list[DictEntry]:
    """One entry per known column title found in the pages, in text order. A title may wrap across lines or carry
    extra spaces in the PDF text; an entry runs until the next title. A title inside a longer matched title does not
    count, and only the first place of a title is its entry."""
    text = ""
    starts: list[tuple[int, int]] = []  # (offset in text, page)
    for page, page_text in pdf_pages:
        starts.append((len(text), page))
        text += (page_text or "") + "\n"

    def page_at(offset: int) -> int:
        page = starts[0][1] if starts else 0
        for begin, number in starts:
            if begin <= offset:
                page = number
        return page

    seen: set[str] = set()
    matches: list[tuple[int, int, str]] = []
    for title in titles:
        words = _clean(title).split(" ")
        if not words or not words[0] or title in seen:
            continue
        seen.add(title)
        pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(w) for w in words) + r"(?![A-Za-z0-9])"
        for found in re.finditer(pattern, text, re.IGNORECASE):
            matches.append((found.start(), found.end(), title))
    kept = [m for m in matches
            if not any(o is not m and o[0] <= m[0] and m[1] <= o[1] and (o[1] - o[0]) > (m[1] - m[0])
                       for o in matches)]
    first: dict[str, tuple[int, int, str]] = {}
    for match in sorted(kept):
        first.setdefault(match[2], match)
    ordered = sorted(first.values())
    entries = []
    for index, (begin, end, title) in enumerate(ordered):
        stop = ordered[index + 1][0] if index + 1 < len(ordered) else len(text)
        entries.append(DictEntry(title=title, text=_clean(text[end:stop]), page=page_at(begin), source=source))
    return entries


def read_catalogue(obj: object, key: str) -> Catalogue | None:
    """A CKAN-style record, at the top level or under "result"; None when it is not one."""
    if not isinstance(obj, Mapping):
        return None
    record = obj.get("result") if isinstance(obj.get("result"), Mapping) else obj
    raw = record.get("resources")
    resources = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, Mapping):
            resources.append(tuple(_clean(str(item.get(field) or "")) for field in ("name", "description", "format")) +
                             (str(item.get("url") or "").strip(),))
    notes = _clean(str(record.get("notes") or ""))
    if not resources and not notes:
        return None
    return Catalogue(key=key, title=_clean(str(record.get("title") or record.get("name") or "")), notes=notes,
                     resources=tuple(resources))  # type: ignore[arg-type]


def _file_forms(name: str) -> set[str]:
    """Normalised forms of a file or resource name: with and without its extension, case and punctuation ignored."""
    name = unquote(name or "").split("?")[0].split("#")[0].replace("\\", "/").rsplit("/", 1)[-1]
    forms = {re.sub(r"[^a-z0-9]", "", name.lower())}
    if re.search(r"\.[A-Za-z0-9]{2,5}$", name):
        forms.add(re.sub(r"[^a-z0-9]", "", name.rsplit(".", 1)[0].lower()))
    forms.discard("")
    return forms


def _supplied_as(resource: tuple[str, str, str, str], supplied: Sequence[str]) -> str | None:
    name, _, _, url = resource
    mine = _file_forms(url) | _file_forms(name)
    for file_name in supplied:
        if mine & _file_forms(file_name):
            return file_name
    return None


_FILE_WORDS = frozenset("supplied provided file input missing available".split())


def asks_about_files(part: str) -> bool:
    """True when the part asks about files or inputs: it uses one of the general words supplied, provided, file(s),
    input(s), missing, available."""
    return any(_base(word) in _FILE_WORDS or word.lower() in _FILE_WORDS for word in re.findall(r"[A-Za-z]+", part or ""))


def catalogue_facts(cat: Catalogue, supplied_files: Sequence[str], part: str, limit: int) -> list[Fact]:
    """One fact per resource (name, format, first sentence of its description, supplied or not) and one for the
    first sentence of the notes. Resources sharing words or numbers with the part come first, then the notes, then the
    rest. For a part that asks about files or inputs the resources with no matching supplied file come first (ordered
    by overlap with the part, then catalogue order), each saying so."""
    part_words = _words(part) - _FILE_WORDS
    part_numbers = _numbers(part)
    files = asks_about_files(part)
    ranked: list[tuple[int, int, int, Fact]] = []
    for index, resource in enumerate(cat.resources):
        name, description, fmt, _ = resource
        have = _supplied_as(resource, supplied_files)
        fmt_text = f" ({fmt})" if fmt else ""
        gist = _first_sentence(description)
        about = f" Its description starts: {_short(gist)}" if gist else ""
        status = (f"A matching file was provided: {have}." if have
                  else "No matching file was provided.")
        sentence = _clean(f"Catalogue resource {name or 'unnamed'}{fmt_text}.{about} {status}")
        overlap = (len(part_words & _words(name + " " + description))
                   + len(part_numbers & _numbers(name + " " + description)))
        fact_keys = (_keys(sentence, have, name) if have
                     else (_keys(sentence, name) or _keys(sentence, "No matching file was provided")))
        fact = Fact(topic="catalogue", name=f"catalogue resource {name}", value=bool(have),
                    refs=(RowRef(file=cat.key, field=f"resources/{index}"),),
                    sentence=sentence, keys=fact_keys)
        rank = 0 if overlap else 2
        if files and not have:
            rank = -1
        ranked.append((rank, -overlap, index, fact))
    gist = _first_sentence(cat.notes)
    if gist:
        sentence = f"Catalogue notes: {_short(gist)}"
        fact = Fact(topic="catalogue", name="catalogue notes", value=gist,
                    refs=(RowRef(file=cat.key, field="notes"),),
                    sentence=sentence, keys=_keys(sentence, cat.title))
        ranked.append((1, 0, -1, fact))
    ranked.sort(key=lambda r: (r[0], r[1], r[2]))
    return [fact for _, _, _, fact in ranked][:max(limit, 0)]


# --- sentences of the documents -----------------------------------------------------------------------------------

def _sources(entries: Sequence[DictEntry], cat: Catalogue | None,
             guide_texts: Sequence[str]) -> list[tuple[str, str, str, str]]:
    """(sentence, where it comes from, file key, field in the file) for every sentence of every document; the field
    is "notes" or "resources/<index>" in the catalogue record (resources are told apart by index, not by name)."""
    found: list[tuple[str, str, str, str]] = []
    for entry in entries:
        for sentence in _sentences(entry.text):
            found.append((sentence, f"dictionary entry of {entry.title}", entry.source, ""))
    if cat is not None:
        for sentence in _sentences(cat.notes):
            found.append((sentence, "catalogue notes", cat.key, "notes"))
        for number, (name, description, _, _) in enumerate(cat.resources):
            for sentence in _sentences(description):
                found.append((sentence, f"catalogue resource {name}", cat.key, f"resources/{number}"))
    for text in guide_texts:
        for sentence in _sentences(text):
            found.append((sentence, "guide", "guide", ""))
    return found


def _doc_keys(rendered: str, part_words: set[str], value_words: Sequence[str]) -> tuple[str, ...]:
    """Up to 3 literal phrases or matched content words from `rendered` to guard a document fact."""
    hits: list[str] = []
    for phrase in value_words:
        if phrase:
            pattern = r"(?<![A-Za-z0-9])" + r"\s+".join(re.escape(p) for p in _clean(phrase).split(" ")) + r"(?![A-Za-z0-9])"
            match = re.search(pattern, rendered, re.IGNORECASE)
            if match is not None:
                hits.append(match.group(0))
    for match in _WORD.finditer(rendered):
        word = match.group(0)
        if _base(word) in part_words:
            hits.append(word)
    return _keys(rendered, *hits[:3])


def doc_facts(part: str, question: str, entries: Sequence[DictEntry], cat: Catalogue | None,
              guide_texts: Sequence[str], limit: int, value_words: Sequence[str] = ()) -> list[Fact]:
    """Sentences of the documents ranked by the content words they share with the part, +1.5 for each column title
    or value word of `value_words` they contain, +1 for each number of the part they contain. A sentence must share
    at least one word with the part or contain a value word. Best first, no duplicates, at most `limit`. `question` is not used for the
    ranking: only the part decides what is relevant."""
    part_words = _words(part)
    part_numbers = _numbers(part)
    scored: list[tuple[float, int, Fact]] = []
    seen: set[str] = set()
    for index, (sentence, where, key, field) in enumerate(_sources(entries, cat, guide_texts)):
        shared = len(part_words & _words(sentence))
        if shared == 0 and not any(_contains_phrase(sentence, word) for word in value_words):
            continue
        marker = _clean(sentence).lower()
        if marker in seen:
            continue
        seen.add(marker)
        score = float(shared)
        score += 1.5 * sum(1 for word in value_words if _contains_phrase(sentence, word))
        score += len(part_numbers & _numbers(sentence))
        rendered = f"From the {where}: {_short(sentence)}"
        fact = Fact(topic="docs", name=where, value=sentence,
                    refs=(RowRef(file=key, field=field),),
                    sentence=rendered, keys=_doc_keys(rendered, part_words, value_words))
        scored.append((score, index, fact))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [fact for _, _, fact in scored][:max(limit, 0)]


# --- threshold rules ----------------------------------------------------------------------------------------------

_COMPARATORS = (
    ("not more than", "<="), ("not less than", ">="), ("less than", "<"), ("fewer than", "<"),
    ("more than", ">"), ("greater than", ">"), ("at least", ">="), ("at most", "<="), ("up to", "<="),
    ("exactly", "=="), ("below", "<"), ("under", "<"), ("above", ">"), ("over", ">"),
)
_COMPARATOR_RE = "|".join(re.escape(c) for c, _ in _COMPARATORS)
_OPS = dict(_COMPARATORS)
# A unit is one word, or a prefix word with a unit word ("kilo watts"), optionally followed by "hours".
_UNIT = r"(?:(?:milli|kilo|mega|giga|tera)[\s-]*)?[A-Za-z%][A-Za-z%/]*(?:[\s-]+hours?)?"
_RULE = re.compile(r"\b(?P<cmp>" + _COMPARATOR_RE + r")\s+(?P<num>" + _NUMBER + r")\s*(?P<unit>" + _UNIT + r")"
                   r"(?:\s+(?:per|in\s+an?|an?|each|every)\s+(?P<per>[A-Za-z]+))?", re.IGNORECASE)
_QUANTITY = re.compile(r"(?<![\w.])(?P<num>" + _NUMBER + r")\s*(?!(?:per|in|an?|each|every)\b)"
                       r"(?P<unit>" + _UNIT + r")?"
                       r"(?:\s+(?:per|in\s+an?|an?|each|every)\s+(?P<per>[A-Za-z]+))?", re.IGNORECASE)
_LIST_GAP = re.compile(r"\s*(?:,|&|\band\b|\bor\b|\bto\b)?\s*(?:\band\b|\bor\b)?\s*$", re.IGNORECASE)


def _unit_key(unit: str) -> str:
    compact = re.sub(r"[\s-]+", "", unit)
    return _base(compact) if compact.isalpha() else compact.lower()


def _meets(op: str, value: float, limit: float) -> bool:
    return {"<": value < limit, "<=": value <= limit, ">": value > limit, ">=": value >= limit,
            "==": value == limit}[op]


def rule_facts(part: str, question: str, cat: Catalogue | None, entries: Sequence[DictEntry],
               guide_texts: Sequence[str], limit: int) -> list[Fact]:
    """Threshold sentences ("less than N unit [per period]", "at least N unit", ...) of the documents, applied to
    each number of the part that carries the same unit itself, adjacent or as the shared trailing unit of a list. Each
    fact is a computed comparison: the number, whether it meets the quoted condition, and where the condition comes from."""
    parsed = []  # [raw, value, unit, per, comparator written just before it, start, end]
    for found in _QUANTITY.finditer(part):
        value = _number_value(found.group("num").rstrip(",."))
        if value is None:
            continue
        before = part[:found.start()].rstrip().lower()
        written = next((word for word, _ in _COMPARATORS if before.endswith(word)), "")
        unit, per = found.group("unit"), found.group("per")
        if unit and (unit.lower() in _FUNCTION or unit.lower() in _STOP):
            unit = None
        parsed.append([found.group("num").rstrip(",."), value, unit, per, written, found.start(), found.end()])
    for index in range(len(parsed) - 2, -1, -1):  # "3 and 40 MWh": the trailing unit applies to each number
        here, after = parsed[index], parsed[index + 1]
        if here[2] is None and after[2] and _LIST_GAP.fullmatch(part[here[6]:after[5]]):
            here[2], here[3] = after[2], here[3] or after[3]
    quantities = [tuple(q) for q in parsed]
    facts: list[Fact] = []
    seen: set[str] = set()
    for sentence, where, key, field in _sources(entries, cat, guide_texts):
        for rule in _RULE.finditer(sentence):
            unit = rule.group("unit")
            if unit.lower() in _STOP or unit.lower() in _FUNCTION:
                continue
            limit_value = _number_value(rule.group("num"))
            per = rule.group("per")
            if limit_value is None:
                continue
            wanted = _unit_key(unit)
            for raw, value, q_unit, q_per, written, _, _ in quantities:
                if written == rule.group("cmp").lower() and value == limit_value:
                    continue  # the part repeats the rule's own threshold, it is not a value to test
                if not q_unit or _unit_key(q_unit) != wanted:
                    continue  # only a number that carries the rule's unit itself (or the shared unit of a list)
                if per and q_per and _base(q_per) != _base(per):
                    continue
                op = _OPS[rule.group("cmp").lower()]
                unit = " ".join(rule.group("unit").split())
                label = f"{unit} per {per}" if per else unit
                condition = f"{rule.group('cmp').lower()} {rule.group('num')} {label}"
                verdict = "meets" if _meets(op, value, limit_value) else "does not meet"
                text = f"{raw} {label}: {verdict} the condition '{condition}' quoted from the {where}"
                if text in seen:
                    continue
                seen.add(text)
                rendered = text + "."
                # note: where the rule comes from; for the guide the field holds the sentence, to find its line
                facts.append(Fact(topic="rule", name=f"threshold {condition}", value=verdict == "meets",
                                  refs=(RowRef(file=key, field=sentence if where == "guide" else field),), note=where,
                                  sentence=rendered, keys=_keys(rendered, condition, verdict, raw)))
    return facts[:max(limit, 0)]
