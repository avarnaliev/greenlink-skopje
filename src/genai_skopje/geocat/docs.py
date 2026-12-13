"""Documents of the GeoJSON-catalogue family (line K03): the CKAN catalogue records and the reading guide
as facts and as ranked sentences.

Callers pass parsed objects and texts; nothing here reads a file or calls a model. A sentence is ranked against a part
of the question only by general overlap: words both texts hold after case and umlaut folding and plural base (English
guide words, international words and cognates), the data values the caller names, numbers, and the catalogue of the
file the part names by role. There is no vocabulary of a particular dataset.
"""

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.gtfs.facts import Fact, RowRef

MIN_TEXT_WORDS = 12
MAX_SENTENCE_CHARS = 350
MAX_FIELD_CHARS = 80
MIN_SCORE = 1.0

# Interval words in German, French and English with an English gloss, one word each (a general dictionary). The ae/oe/ue
# spellings are generated from the umlaut ones.
_WORD_GLOSS_BASE = {
    "täglich": "daily", "wöchentlich": "weekly", "monatlich": "monthly", "vierteljährlich": "quarterly",
    "halbjährlich": "half-yearly", "jährlich": "yearly", "unregelmässig": "irregular",
    "quotidien": "daily", "hebdomadaire": "weekly", "mensuel": "monthly", "trimestriel": "quarterly",
    "semestriel": "half-yearly", "annuel": "yearly", "irrégulier": "irregular",
}


def _umlaut_spellings(word: str) -> set[str]:
    return {word, word.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")}


WORD_GLOSS = {spelling: gloss for word, gloss in _WORD_GLOSS_BASE.items() for spelling in _umlaut_spellings(word)}

_STOP = frozenset("""about above after again also because been before being between both could does doing down during
each from have having here into just more most much must only other over same should some such than that their them
then there these they this those through under until very want were what when where which while will with would your
whole every all any""".split())

_NUMBER_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
                 "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
                 "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
                 "nineteen": "19", "twenty": "20"}

_WORD = re.compile(r"[a-zA-ZäöüÄÖÜéèàçêâôß]+|\d+[a-zA-Z]*(?:[.,]\d+)?")
# A general time marker (English, German, French; a compound such as "xxxstand" counts) followed by a date or a year.
_STAND = re.compile(
    r"(?:\bas of|\bvalid(?:\s+(?:as of|from))?|\bdated?|\bstatus|\bstate|\b\w*stand|\b\w*datum|\bgültig|\bgueltig|"
    r"\bétat|\betat|\bau|\bvalide)\s*:?\s*(?:of\s+|vom\s+|von\s+|du\s+|le\s+)?"
    r"(\d{1,2}\.\s?\d{1,2}\.\s?\d{4}|\d{1,2}\.\s?\d{4}|\d{4})", re.IGNORECASE)
_ASKS_WHEN = re.compile(r"\b(?:years?|dates?|when|as of)\b", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+")
_ID_LIKE = re.compile(r"^(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{20,})$")
_EMAIL = re.compile(r"\S+@\S+\.\S+")
_SKIPPED_KEYS = frozenset({"title", "name", "id", "notes"})
_PORTAL_KEYS = frozenset({
    "license_id", "license_title", "maintainer", "maintainer_email", "metadata_created",
    "metadata_modified", "owner_org", "state", "type", "url", "data_publisher",
})
MAX_SUMMARY_CHARS = 180


@dataclass(frozen=True)
class Catalogue:
    """One CKAN record: the short descriptive fields and the long texts, each with its JSON pointer."""
    label: str
    stem_words: tuple[str, ...]
    title: str
    name: str
    fields: tuple[tuple[str, str], ...]
    texts: tuple[tuple[str, str], ...]
    summary: str = ""


def _pointer_part(key: object) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def _long_texts(value: object, pointer: str, out: list[tuple[str, str]]) -> None:
    stack: list[tuple[object, str]] = [(value, pointer)]
    while stack:
        current, ptr = stack.pop()
        if isinstance(current, str):
            if len(current.split()) >= MIN_TEXT_WORDS:
                out.append((ptr, current))
        elif isinstance(current, dict):
            for key, item in reversed(list(current.items())):
                stack.append((item, f"{ptr}/{_pointer_part(key)}"))
        elif isinstance(current, list):
            for index in range(len(current) - 1, -1, -1):
                stack.append((current[index], f"{ptr}/{index}"))


def _field_text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, list):
        return ", ".join(str(i).strip() for i in value if isinstance(i, (str, int, float)) and str(i).strip())
    return ""


def _short_field(value: object) -> str:
    """A short scalar field (a string or a list of strings) of at most 80 characters, no URL, no id or uuid."""
    if isinstance(value, list) and any(not isinstance(item, str) for item in value):
        return ""
    text = _field_text(value) if isinstance(value, (str, list)) else ""
    if (not text or text in ("[]", "{}") or len(text) > MAX_FIELD_CHARS
            or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*://", text) or _ID_LIKE.match(text)):
        return ""
    return text


def _notes_summary(notes: object) -> str:
    if not isinstance(notes, str):
        return ""
    sents = _sentences(notes)
    return _cut(sents[0][1], MAX_SUMMARY_CHARS) if sents else ""


def read_catalogue(obj: object, label: str, stem_words: Sequence[str]) -> Catalogue | None:
    """A Catalogue from a parsed `package_show` object; None unless it has a dict `result` with notes or title."""
    if not isinstance(obj, dict):
        return None
    result = obj.get("result")
    if not isinstance(result, dict) or not (result.get("notes") or result.get("title")):
        return None
    fields = tuple((str(key), text) for key, value in result.items()
                   if str(key) not in _SKIPPED_KEYS and (text := _short_field(value)))
    texts: list[tuple[str, str]] = []
    _long_texts(result, "/result", texts)
    return Catalogue(label=label, stem_words=tuple(w.lower() for w in stem_words),
                     title=_field_text(result.get("title")), name=_field_text(result.get("name")),
                     fields=fields, texts=tuple(texts), summary=_notes_summary(result.get("notes")))


def _gloss_word(match: re.Match[str]) -> str:
    word = match.group(0)
    low = word.lower()
    gloss = WORD_GLOSS.get(low) or WORD_GLOSS.get(low.removesuffix("en")) or WORD_GLOSS.get(low.removesuffix("e"))
    return f"{word} ({gloss})" if gloss else word


def _gloss(value: str) -> str:
    """The value with each known interval or metadata word followed by its English gloss, word by word."""
    return re.sub(r"[^\W\d_]+", _gloss_word, value)


def _cat_tokens(cat: Catalogue) -> set[str]:
    title_words = {w.lower() for w in _WORD.findall(cat.title) if len(w) >= 2 and w.lower() not in _STOP}
    return set(cat.stem_words) | title_words


def _ordered(catalogues: Sequence[Catalogue], part: str, role_words: Sequence[str] = ()) -> list[Catalogue]:
    words = {w.lower() for w in _WORD.findall(part)} | {w.lower() for w in role_words}
    near = [c for c in catalogues if words & _cat_tokens(c)]
    return near + [c for c in catalogues if c not in near]


def clean_markdown(line: str) -> str:
    """A line without bold marks, links as their text, images and html tags."""
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line)
    line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
    line = re.sub(r"<[^>]+>", " ", html.unescape(line))
    line = re.sub(r"\(?https?://[^\s)]+\)?", "", line)
    line = line.replace("***", "").replace("**", "")
    return re.sub(r"\s+", " ", line).strip()


def _cut(text: str, limit: int = MAX_SENTENCE_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(",;:") + " ..."


def _stand_facts(cat: Catalogue) -> list[Fact]:
    facts = []
    for pointer, text in cat.texts:
        previous = ""
        for raw in text.replace("\r", "").split("\n"):
            if re.match(r"\s*!\[", raw):
                continue
            line = clean_markdown(_BULLET.sub("", raw))
            if not line:
                continue
            for match in _STAND.finditer(line):
                rest = (line[:match.start()] + line[match.end():]).strip(" ;,:.-()")
                subject = line if len(rest) >= 15 or not previous else f"{previous} / {line}"
                when = re.sub(r"\s+", "", match.group(1))
                facts.append(Fact(
                    topic="catalogue", name=f"data as of {when}", value=when,
                    refs=(RowRef(file=cat.label, row=None, field=pointer),),
                    sentence=f'Data as of {when}: "{_cut(subject)}" (catalogue "{cat.title or cat.name}").',
                    keys=(when,)))
            previous = line
    return facts


def catalogue_facts(catalogues: Sequence[Catalogue], part: str, limit: int,
                    role_words: Sequence[str] = ()) -> list[Fact]:
    """The descriptive record of each catalogue as a sentence, then its "data as of" statements."""
    records: list[Fact] = []
    stands: list[Fact] = []
    part_words = {w.lower() for w in _WORD.findall(part)}
    near_in_part = [c for c in catalogues if part_words & _cat_tokens(c)]
    for cat in _ordered(catalogues, part, role_words):
        cat_stands = _stand_facts(cat)
        stand_dates = list(dict.fromkeys(str(f.value) for f in cat_stands))
        shown_fields = [(key, text) for key, text in cat.fields if key.lower() not in _PORTAL_KEYS] or list(cat.fields)
        is_temporal = lambda kv: (any(c.isdigit() for c in kv[1]) and kv[0].lower() != "version") or (
            kv[1].lower() in WORD_GLOSS or "time" in kv[0].lower() or "date" in kv[0].lower()
            or "update" in kv[0].lower())
        temporal = [kv for kv in shown_fields if is_temporal(kv)]
        other = [kv for kv in shown_fields if not is_temporal(kv)]
        primary = ([f'{key} "{_gloss(text)}"' for key, text in temporal]
                   + ([f'dataAsOf "{", ".join(stand_dates)}"'] if stand_dates else [])
                   + ([f'summary "{cat.summary}"'] if cat.summary else []))
        secondary = [f'{key} "{_gloss(text)}"' for key, text in other]
        inner = ", ".join(x for x in (cat.name, f'file {" ".join(cat.stem_words)}' if cat.stem_words else "") if x)
        head = f'Catalogue record "{cat.title}"' + (f" ({inner})" if inner else "")
        bits = list(primary)
        for item in secondary:
            candidate = head + ": " + "; ".join([*bits, item]) + "."
            if not bits or len(candidate) <= MAX_SENTENCE_CHARS:
                bits.append(item)
        sentence = head + (": " + "; ".join(bits) + "." if bits else ".")
        pointer = "/result/" + (cat.fields[0][0] if cat.fields else "title")
        key_vals = [text for key, text in shown_fields
                    if text in sentence and not key.lower().startswith("metadata_") and key.lower() != "version"
                    and (any(c.isdigit() for c in text) or text.lower() in WORD_GLOSS)]
        if not key_vals:
            key_vals = [text for _, text in shown_fields
                        if text in sentence and (any(c.isdigit() for c in text) or text.lower() in WORD_GLOSS)]
        if not key_vals:
            key_vals = [text for _, text in shown_fields if text in sentence]
        record_keys = tuple(dict.fromkeys(key_vals))[:4]
        if not record_keys and cat.title and cat.title in sentence:
            record_keys = (cat.title,)
        records.append(Fact(topic="catalogue", name=f"catalogue record {cat.title or cat.name}",
                          value="; ".join(bits), refs=(RowRef(file=cat.label, row=None, field=pointer),),
                          sentence=sentence, keys=record_keys))
        stands.extend(cat_stands)
    if _ASKS_WHEN.search(part):
        facts = stands + records
    elif len(near_in_part) >= 2:
        facts = records + stands
    else:
        facts = records[:1] + stands + records[1:]
    return facts[:max(limit, 0)]




# --- sentences of the documents, scored against the part ---------------------------------------------------------

_FOLD = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "é": "e", "è": "e", "à": "a", "ç": "c", "ê": "e", "â": "a",
                       "ô": "o", "Ä": "A", "Ö": "O", "Ü": "U"})


def _plural_base(word: str) -> str:
    """A plural put back: "-ies" to "-y", "-es" cut after s, x, z, ch or sh, else "-s" cut (not from "-ss")."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("ses", "xes", "zes", "ches", "shes")):
        return word[:-2]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def shared_words(text: str) -> set[str]:
    """The words of a text that can be shared between German, French and English texts: after case and umlaut folding
    and plural base, a word of 4+ letters that is no stop word, and a word of 3+ characters that is all capitals or
    holds a digit and a letter. Pure numbers are left to the number match."""
    out = set()
    for token in re.findall(r"[^\W_]+", text):
        folded = token.translate(_FOLD).lower()
        if token.isdigit():
            continue
        if len(token) >= 3 and (token.isupper() or (any(c.isdigit() for c in token) and any(c.isalpha() for c in token))):
            out.add(folded)
        elif len(token) >= 4 and token.isalpha() and folded not in _STOP:
            out.add(_plural_base(folded))
    return out


def numbers_of(text: str) -> set[str]:
    """The numbers of a text as digit text, number words one to twenty included."""
    numbers: set[str] = set()
    for token in _WORD.findall(text.lower()):
        if token[0].isdigit():
            digits = re.match(r"\d+(?:[.,]\d+)?", token)
            assert digits is not None
            numbers.add(digits.group(0).replace(",", "."))
        elif token in _NUMBER_WORDS:
            numbers.add(_NUMBER_WORDS[token])
    return numbers


def _has_number(number: str, low: str) -> bool:
    """The number as a token of the sentence, also followed by a unit (8m, 8 m, 10cm), not inside another number."""
    return re.search(r"(?<![\d.,])" + re.escape(number) + r"(?![\d]|[.,]\d)", low) is not None


def _sentences(text: str) -> list[tuple[int, str]]:
    """(1-based line number, sentence) of each sentence or bullet line of a text, markdown cleaned."""
    out = []
    for number, raw in enumerate(text.replace("\r", "").split("\n"), start=1):
        if re.match(r"\s*!\[", raw):
            continue
        line = re.sub(r"^#+\s*", "", clean_markdown(_BULLET.sub("", raw)))
        if not line:
            continue
        for piece in re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜÉ0-9\"'(])", line):
            piece = piece.strip()
            if len(piece) >= 8 and not piece.endswith(":") and len(piece.split()) >= 4 and not _EMAIL.search(piece):
                out.append((number, _cut(piece)))
    return out


def _stems_of(catalogues: Sequence[Catalogue], label: str) -> str:
    for cat in catalogues:
        if cat.label == label and cat.stem_words:
            return " ".join(cat.stem_words)
    return label


def doc_sentence_facts(part: str, question: str, catalogues: Sequence[Catalogue],
                       guide_texts: Sequence[tuple[str, str]], limit: int,
                       value_words: Sequence[str] = ()) -> list[Fact]:
    """The best-matching sentences of the catalogue texts and the reading guide for the part, best first.
    A sentence scores 1 per word shared with the part (see `shared_words`), 0.5 per further word shared with the
    question, 1 per number of the part it holds, 1.5 per `value_words` entry it holds as a word (0.5 as part of a
    compound), and 1 more when it is from the catalogue of a file the part names by role (a stem word of the
    catalogue); the bonus needs another match. Ties break by shorter sentence, then document order. The minimum score
    is `MIN_SCORE`."""
    part_shared = shared_words(part)
    part_numbers = numbers_of(part)
    values = sorted({v.lower() for v in value_words if len(re.sub(r"[^a-zA-ZäöüÄÖÜéèàç]", "", v)) >= 4})
    signals = len(part_shared) + len(part_numbers) + len(values)
    if signals == 0 or limit <= 0:
        return []
    question_shared = shared_words(question) - part_shared
    part_tokens = {w.lower() for w in _WORD.findall(part)}
    near = [c for c in catalogues if part_tokens & set(c.stem_words)]
    ordered_cats = near + [c for c in catalogues if c not in near]
    sources = [("cat", cat, pointer, text) for cat in ordered_cats for pointer, text in cat.texts]
    sources += [("guide", None, label, text) for label, text in guide_texts]
    candidates: list[tuple[float, int, int, Fact]] = []
    seen: set[str] = set()
    order = 0
    for kind, cat, where, text in sources:
        named = cat is not None and bool(part_tokens & set(cat.stem_words))
        for number, sentence in _sentences(text):
            order += 1
            low = sentence.lower()
            if low in seen:
                continue
            words = shared_words(sentence)
            score = float(len(part_shared & words))
            score += sum(_has_number(n, low) for n in part_numbers)
            for v in values:
                if re.search(r"(?<![a-zäöüéèàç0-9])" + re.escape(v), low):
                    whole = re.search(r"(?<![a-zäöüéèàç0-9])" + re.escape(v) + r"(?![a-zäöüéèàç0-9])", low)
                    score += 1.5 if whole else 0.5
                elif (any(c.isdigit() for c in v) or len(v) >= 6) and v in low:
                    score += 0.5
            if score <= 0:
                continue
            score += (1 if named else 0) + 0.5 * len(question_shared & words)
            if score < MIN_SCORE:
                continue
            seen.add(low)
            if cat is not None:
                lead = f"Catalogue text of the {_stems_of(catalogues, cat.label)} file (German)"
                ref = RowRef(file=cat.label, row=None, field=where)
            else:
                lead = "Reading guide"
                ref = RowRef(file=where, row=number, field="")
            full = f'{lead}: "{sentence}"'
            doc_keys: list[str] = []
            for n in sorted(part_numbers):
                m_num = re.search(r"(?<![\d.,])" + re.escape(n) + r"(?![\d]|[.,]\d)", sentence)
                if m_num and m_num.group(0) not in doc_keys:
                    doc_keys.append(m_num.group(0))
            for token in re.findall(r"[^\W_]+", sentence):
                folded = token.translate(_FOLD).lower()
                is_code = len(token) >= 3 and (
                    token.isupper() or (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)))
                if is_code and (folded in part_shared or any(v in folded for v in values)) and token not in doc_keys:
                    doc_keys.append(token)
                if len(doc_keys) >= 4:
                    break
            candidates.append((score, len(sentence), order, Fact(
                topic="doc", name="document sentence", value=sentence, refs=(ref,),
                sentence=full, keys=tuple(doc_keys[:4]))))
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    return [c[3] for c in candidates[:limit]]
