"""An approximate local version of the challenge metric, for development on Train only.

Zindi's LLM judge scores each required answer element: correctness c and evidence support e (1, 0.5 or 0), element
score 0.8*c + 0.2*c*e, averaged per question, then per case, per domain and equally across domains. We do not have
its element lists, so the elements here are taken from the reference answer: a leading yes/no, and every number with
the decimals it shows. An answer with neither is one text element judged by word overlap. This is an approximation
for comparing our own versions, not a forecast of the leaderboard.

Evidence: each file named in a reference item must be cited, with all its locator tokens (cells, row numbers,
key=value values) as whole tokens in the locator part of a predicted item (review, 15.11.2026).

Two modes (package P1, 17.11.2026; review rounds 1 and 2); score-dev prints both. v1 is the scorer as it was. Fair
mode, given the question with its Context:
- masks a code the question names (a token with a digit and a letter, as Z-12 or 1912/A1) and a number token it
  names (whole digits joined by [scoring] number_token_separators, as 1234/5 or 23/06/2026; never a decimal) in the
  reference and in the prediction, and leaves out every number of the reference whose value the question gives,
  including the numbers of its number tokens, as written or with its
  sign ("1,234" is 1234; "fell by 7.5" is -7.5; "2011-2016" and "2011/2016" are two numbers). When the question gives
  every number and there is no verdict, the numbers stay: the answer chose among them;
- reads a sign: "+", "-" or U+2212, else a [scoring] decrease or increase word up to 3 words before the number, or a
  comparative ("lower"/"higher") right after it. Another number, a punctuation mark or a stop word ("to", "than",
  "from", "of") ends the search, and a comparative before a number needs a link word ("lower by 3"). A signed
  reference gets full credit for the same sign, magnitude_only_credit for the number without a sign and 0 for the
  opposite sign; an unsigned reference compares the value as written;
- counts a leading yes/no only when punctuation, a new line or the end follows it, in the reference and in the
  prediction.

Known limitations (review, 15.11.2026; fair mode, package P1, 17.11.2026 and review rounds 1 and 2):
- v1: codes with digits such as zone "1912/A1" become number elements, so an answer that leaves out the code scores
  lower. Fair mode masks a code only when the question names it the same way.
- A reference that starts with yes/no and also has no numbers is judged on the verdict alone, not the explanation.
- A yes/no in the middle of a reference ("No—the residential total ...") is not an element.
- Neither mode reads a yes/no behind quotes or Markdown: '"No,"', '**No**,' and '> No' give no verdict.
- v1: a leading "No" of a sentence ("No figure is shown") is a verdict, and a sign word is ignored ("decreased by
  131.37" does not match -131.37).
- Fair mode: a sign word up to 3 words before a level still signs it when no stop word, number or punctuation stands
  between ("fell sharply in 2016" stops at 2016, but "rose in all 12 zones" signs 12).
- Fair mode: a number of the answer with the value of any number of the question is left out, even when it counts
  something else ("3 trees" for a question about note 3), unless every number of the answer is such a number.
"""

import re
import tomllib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from importlib import resources
from pathlib import Path
from statistics import mean

from genai_skopje.config import SETTINGS_FILE, ConfigError, _read_config, _table
from genai_skopje.dataset import TrainExample
from genai_skopje.submission import Answer

_SCORING = "scoring"

_NUMBER = re.compile(r"(?<![\w.,/])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_VERDICT = re.compile(r"\s*(yes|no)\b", re.IGNORECASE)
# Fair mode: punctuation, a new line or the end must follow, so "No figure is shown" gives no verdict (package P1,
# 17.11.2026); brackets, "?", "/", the ellipsis and the dashes U+2010, U+2011, U+2013 to U+2015 too (review round 1).
_FAIR_VERDICT = re.compile(r"\s*(yes|no)[^\S\n]*(?:[,.;:!?()/\N{HORIZONTAL ELLIPSIS}\N{HYPHEN}"
                           r"\N{NON-BREAKING HYPHEN}\N{EN DASH}\N{EM DASH}\N{HORIZONTAL BAR}-]|\n|$)", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")
_LOCATOR_TOKEN = re.compile(r"[A-Za-z]{0,3}\d+[A-Za-z0-9/]*")
_KEY_VALUE = re.compile(r"=([^\s,;]+)")
# Up to 10 characters after the dot: .geojson and .sqlite are source types too (second review, 15.11.2026).
_FILE_NAME = re.compile(r"^[\w.\-]+\.[A-Za-z0-9]{2,10}$")
# The ID tokens of genai_skopje.retrieval.query: "/" and "-" between word characters and "." between two digits keep
# one token, as in 1912/A1, Z-12 or 23.06.2026 (package P1, 17.11.2026).
_TOKEN = re.compile(r"\w+(?:(?:[/-]|(?<=\d)\.(?=\d))\w+)*")
_DIGIT = re.compile(r"\d")
# A code holds a letter: "2011-2016" and "2011/2016" are two numbers (the owner's decision of 17.11.2026).
_LETTER = re.compile(r"[^\W\d_]")
_DIGIT_SLASH = re.compile(r"(?<=\d)/(?=\d)")
# A decimal such as 12.5 is a number, never a number token (review round 2, 17.11.2026).
_DECIMAL = re.compile(r"\d+\.\d+")
_WORD_CHARACTER = re.compile(r"\w")
# Fair mode (package P1, 17.11.2026): a number as _NUMBER reads it, with "+", "-" or the minus sign U+2212 as its
# sign; a word, with its hyphens ("high-rise" is not "rise", review round 1); a punctuation mark that ends the search
# for a sign word.
_WORD_PATTERN = r"[^\W\d_]+(?:[-\N{HYPHEN}\N{NON-BREAKING HYPHEN}][^\W\d_]+)*"
_SIGN_TOKEN = re.compile(r"(?P<number>(?<![\w.,/])[+\-\N{MINUS SIGN}]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w))"
                         rf"|(?P<word>{_WORD_PATTERN})|(?P<stop>[.,;:!?()\[\]])")
_MARKS = {"+": 1, "-": -1, "\N{MINUS SIGN}": -1}
# One word of a [scoring] list, as _SIGN_TOKEN reads a word.
_SINGLE_WORD = re.compile(_WORD_PATTERN)
# The plan of package P1 (17.11.2026): a sign word up to 3 words before a number; the [scoring] settings give the
# words, the comparatives that may follow a number, and the words that stop the search.
_SIGN_WINDOW = 3


@dataclass(frozen=True)
class Number:
    value: float
    decimals: int
    # Fair mode: the reference gives a sign, explicit or by a word ("fell by 7.5" is -7.5).
    signed: bool = False


@dataclass(frozen=True)
class Verdict:
    word: str


@dataclass(frozen=True)
class Text:
    text: str


Element = Number | Verdict | Text


@dataclass(frozen=True)
class DevScore:
    per_question: dict[str, float]
    by_domain: dict[str, float]
    overall: float


@dataclass(frozen=True)
class ScoringSettings:
    """See [scoring] in settings.toml of this package for each one."""
    decrease_words: tuple[str, ...]
    increase_words: tuple[str, ...]
    magnitude_only_credit: float
    # Review round 1 (17.11.2026).
    comparative_words: tuple[str, ...]
    comparative_link_words: tuple[str, ...]
    sign_stop_words: tuple[str, ...]
    # Review round 2 (17.11.2026).
    number_token_separators: tuple[str, ...]


def load_scoring_settings(config_file: Path | None = None) -> ScoringSettings:
    """The defaults of settings.toml, with `[scoring]` of `config_file` over them when that file exists."""
    defaults = _table(tomllib.loads(resources.files(__package__).joinpath(SETTINGS_FILE).read_text(encoding="utf-8")),
                      _SCORING, Path(SETTINGS_FILE))
    overrides = (_table(_read_config(config_file), _SCORING, config_file)
                 if config_file is not None and config_file.is_file() else {})
    unknown = sorted(set(overrides) - {item.name for item in fields(ScoringSettings)})
    if unknown:
        raise ConfigError(f"{config_file}: unknown scoring setting(s) {', '.join(unknown)} in [{_SCORING}].")
    values = defaults | overrides
    settings = ScoringSettings(**{item.name: _checked(item.name, values[item.name])
                                  for item in fields(ScoringSettings)})
    for word in settings.comparative_words:
        if word not in settings.decrease_words + settings.increase_words:
            raise ConfigError(f"[{_SCORING}] comparative_words: {word} is in neither decrease_words nor "
                              f"increase_words.")
    return settings


def answer_elements(reference: str, asked: str = "", *, fair: bool = False,
                    settings: ScoringSettings | None = None) -> list[Element]:
    """The elements of a reference answer. In fair mode, `asked` is the question with its Context: a code or a number
    token it names is masked in the answer, and a number of the answer with the value of a number it gives is not an
    element."""
    elements: list[Element] = []
    verdict = (_FAIR_VERDICT if fair else _VERDICT).match(reference)
    if verdict:
        elements.append(Verdict(verdict.group(1).lower()))
    if fair:
        settings = settings or load_scoring_settings()
        codes = _codes(asked)
        # As written and with the sign of a word: "-7.5" and "fell by 7.5" give the same value (review round 1).
        given = {value for found in _signed_numbers(_masked(asked, codes), settings)
                 for value in (found.written, found.number.value)}
        numbers = _signed_numbers(_masked_answer(reference, asked, settings), settings)
        new = [found.number for found in numbers if found.written not in given and found.number.value not in given]
        # When the question gives every number and there is no verdict, the numbers stay: the answer chose among
        # them (the owner's decision of 17.11.2026, review round 1).
        elements += new or ([] if elements else [found.number for found in numbers])
    else:
        elements += [_number(match.group()) for match in _NUMBER.finditer(reference)]
    return elements or [Text(reference.strip())]


def element_correctness(element: Element, prediction: str, *, fair: bool = False,
                        settings: ScoringSettings | None = None, asked: str = "") -> float:
    """In fair mode the codes of `asked` are masked in the prediction as in the reference (review round 1)."""
    return _correctness(element, _read(prediction, asked, fair, settings))


def evidence_support(reference: Sequence[str], predicted: Sequence[str]) -> float:
    """1 when every reference item is matched by file and locator, 0.5 when only partly, 0 when not at all."""
    if not reference:
        return 1.0
    average = mean(_item_support(item, predicted) for item in reference)
    return 1.0 if average == 1.0 else 0.5 if average > 0 else 0.0


def score_question(reference_answer: str, reference_evidence: Sequence[str], prediction: Answer, asked: str = "", *,
                   fair: bool = False, settings: ScoringSettings | None = None) -> float:
    """`asked` is the question with its Context; only fair mode uses it."""
    if fair:
        settings = settings or load_scoring_settings()
    support = evidence_support(reference_evidence, prediction.evidence)
    elements = answer_elements(reference_answer, asked, fair=fair, settings=settings)
    # The prediction is read once per question, not once per element (review round 1, 17.11.2026).
    read = _read(prediction.text, asked, fair, settings)
    scores = [0.8 * c + 0.2 * c * support for c in (_correctness(e, read) for e in elements)]
    return round(mean(scores), 6)


def score_dev(examples: Sequence[TrainExample], predictions: Mapping[str, Answer], *, fair: bool = False,
              settings: ScoringSettings | None = None) -> DevScore:
    """One mode at a time: the caller runs it once for v1 and once for fair (package P1, 17.11.2026)."""
    if fair:
        settings = settings or load_scoring_settings()
    per_question: dict[str, float] = {}
    cases: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for example in examples:
        q = example.question
        prediction = predictions.get(q.id)
        score = (score_question(example.answer, example.evidence, prediction, f"{q.question}\n{q.context}",
                                fair=fair, settings=settings) if prediction else 0.0)
        per_question[q.id] = score
        cases[q.domain][q.case_id].append(score)
    by_domain = {domain: round(mean(mean(s) for s in by_case.values()), 6) for domain, by_case in cases.items()}
    overall = round(mean(by_domain.values()), 6) if by_domain else 0.0
    return DevScore(per_question, by_domain, overall)


def _checked(name: str, value: object) -> object:
    if name == "magnitude_only_credit":
        return _credit(name, value)
    if name == "number_token_separators":
        return _separators(name, value)
    return _words(name, value)


def _separators(name: str, value: object) -> tuple[str, ...]:
    # One character each, never one that can be part of a word or a number (review round 2, 17.11.2026).
    if not isinstance(value, list) or not value or not all(
            isinstance(v, str) and len(v) == 1 and not _WORD_CHARACTER.match(v) and not v.isspace() for v in value):
        raise ConfigError(f"[{_SCORING}] {name} must be a non-empty list of single characters that are no letter, "
                          f"digit or space, not {value!r}.")
    return tuple(value)


def _words(name: str, value: object) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
        raise ConfigError(f"[{_SCORING}] {name} must be a non-empty list of words, not {value!r}.")
    # The text is read one word at a time, so "went down" would never match (review round 1, 17.11.2026).
    for word in value:
        if not _SINGLE_WORD.fullmatch(word):
            raise ConfigError(f"[{_SCORING}] {name}: {word!r} is not one word.")
    return tuple(v.casefold() for v in value)


def _credit(name: str, value: object) -> float:
    # bool is an int in Python; "true" is never a credit (as in genai_skopje.config, 15.11.2026).
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"[{_SCORING}] {name} must be a number, not {value!r}.")
    if not 0 <= value <= 1:
        raise ConfigError(f"[{_SCORING}] {name} must be from 0 to 1, not {value}.")
    return float(value)


def _codes(text: str) -> set[str]:
    """The folded codes of `text`: ID tokens with a digit and a letter, as Z-12, AB01c or 1912/A1."""
    return {token.casefold() for token in _TOKEN.findall(text) if _DIGIT.search(token) and _LETTER.search(token)}


def _masked(text: str, codes: set[str]) -> str:
    return _TOKEN.sub(lambda m: " " * len(m.group()) if m.group().casefold() in codes else m.group(), text)


def _masked_answer(text: str, asked: str, settings: ScoringSettings) -> str:
    """A reference or a prediction with the codes and the number tokens of `asked` masked. A number token is a whole
    token of digits joined by number_token_separators, as 1234/5 or 23/06/2026; a decimal is a number. The question
    keeps its number tokens, so their numbers stay numbers it gives (the owner's decision of 17.11.2026, round 2)."""
    separators = "".join(re.escape(separator) for separator in settings.number_token_separators)
    pattern = re.compile(rf"(?<![\w{separators}])\d+(?:[{separators}]\d+)+(?!\w)")
    tokens = {token for token in pattern.findall(asked) if not _DECIMAL.fullmatch(token)}
    return pattern.sub(lambda m: " " * len(m.group()) if m.group() in tokens else m.group(),
                       _masked(text, _codes(asked)))


@dataclass(frozen=True)
class _Found:
    # With the sign of its mark, else of a word near it.
    number: Number
    # As written: only an explicit sign counts.
    written: float


@dataclass(frozen=True)
class _Read:
    """A prediction read once for all the elements of a question; in fair mode, with its numbers and the credit."""
    text: str
    fair: bool
    found: tuple[_Found, ...] = ()
    credit: float = 0.0


def _read(prediction: str, asked: str, fair: bool, settings: ScoringSettings | None) -> _Read:
    if not fair:
        return _Read(prediction, False)
    settings = settings or load_scoring_settings()
    found = tuple(_signed_numbers(_masked_answer(prediction, asked, settings), settings))
    return _Read(prediction, True, found, settings.magnitude_only_credit)


def _correctness(element: Element, read: _Read) -> float:
    match element:
        case Number(value, decimals, signed) if read.fair:
            if not signed:
                return 1.0 if any(_rounds_to(f.written, decimals, value) for f in read.found) else 0.0
            if any(f.number.signed and _rounds_to(f.number.value, decimals, value) for f in read.found):
                return 1.0
            magnitude = any(not f.number.signed and _rounds_to(f.number.value, decimals, abs(value))
                            for f in read.found)
            return read.credit if magnitude else 0.0
        case Number(value, decimals):
            return 1.0 if any(_rounds_to(_number(m.group()).value, decimals, value)
                              for m in _NUMBER.finditer(read.text)) else 0.0
        case Verdict(word):
            verdict = (_FAIR_VERDICT if read.fair else _VERDICT).match(read.text)
            return 1.0 if verdict and verdict.group(1).lower() == word else 0.0
        case Text(text):
            wanted = set(_WORD.findall(text.lower()))
            overlap = len(wanted & set(_WORD.findall(read.text.lower()))) / len(wanted) if wanted else 0.0
            return 1.0 if overlap >= 0.8 else 0.5 if overlap >= 0.4 else 0.0
        case _:
            raise TypeError(f"Not an answer element: {element!r}")


def _signed_numbers(text: str, settings: ScoringSettings) -> list[_Found]:
    """The numbers of `text`, a "/" between digits being a space. "+", "-" or "−" before one is its sign; else a
    decrease or increase word up to _SIGN_WINDOW words before it, or a comparative right after it, gives the sign.
    Another number, a punctuation mark or a stop word ends the search: in "fell by 7.5, from 120.25 to 112.75" only
    7.5 is signed."""
    tokens = [(match.lastgroup, match.group()) for match in _SIGN_TOKEN.finditer(_DIGIT_SLASH.sub(" ", text))]
    found: list[_Found] = []
    for index, (kind, raw) in enumerate(tokens):
        if kind != "number":
            continue
        mark = _MARKS.get(raw[0])
        magnitude = _number(raw.lstrip("".join(_MARKS)))
        sign = mark or _word_sign(tokens, index, settings)
        found.append(_Found(Number(magnitude.value * (sign or 1), magnitude.decimals, sign is not None),
                            magnitude.value * (mark or 1)))
    return found


def _word_sign(tokens: list[tuple[str | None, str]], index: int, settings: ScoringSettings) -> int | None:
    for position in range(index - 1, max(0, index - _SIGN_WINDOW) - 1, -1):
        kind, raw = tokens[position]
        if kind != "word" or raw.casefold() in settings.sign_stop_words:
            break
        sign = _sign_of(raw, settings)
        if sign:
            # A comparative before a number only through a link word: "lower by 3", not "the lower 3 floors".
            linked = tokens[position + 1][1].casefold() in settings.comparative_link_words
            return None if raw.casefold() in settings.comparative_words and not linked else sign
    after = tokens[index + 1] if index + 1 < len(tokens) else None
    if after and after[0] == "word" and after[1].casefold() in settings.comparative_words:
        return _sign_of(after[1], settings)
    return None


def _sign_of(word: str, settings: ScoringSettings) -> int | None:
    folded = word.casefold()
    return -1 if folded in settings.decrease_words else 1 if folded in settings.increase_words else None


def _rounds_to(found: float, decimals: int, value: float) -> bool:
    return abs(round(found, decimals) - value) < 1e-9


def _number(text: str) -> Number:
    digits = text.replace(",", "")
    return Number(float(digits), len(digits.split(".")[1]) if "." in digits else 0)


def _item_support(reference_item: str, predicted: Sequence[str]) -> float:
    """The average support over the files the reference item names: citing one of two files is incomplete."""
    locators = [_locator_part(p).lower() for p in predicted]
    return mean(_file_support(file, rest, locators) for file, rest in _files_in(reference_item))


def _files_in(reference_item: str) -> list[tuple[str, str]]:
    """Split 'a.csv, x; b.gpkg, y; Notes, z' into (a.csv, 'x; Notes, z') and (b.gpkg, 'y')."""
    files: list[tuple[str, str]] = []
    for segment in reference_item.split(";"):
        head, _, rest = segment.strip().partition(",")
        if _FILE_NAME.match(head.strip()) or not files:
            files.append((head.strip().lower(), rest))
        else:
            files[-1] = (files[-1][0], f"{files[-1][1]}; {segment}")
    return files


def _file_support(file: str, rest: str, locators: list[str]) -> float:
    tokens = {t.lower() for t in _LOCATOR_TOKEN.findall(rest) + _KEY_VALUE.findall(rest)}
    best = 0.0
    for locator in (loc for loc in locators if file in loc):
        best = max(best, 1.0 if all(_has_token(locator, t) for t in tokens) else 0.5)
    return best


def _locator_part(item: str) -> str:
    # Only the middle of "SOURCE_ID | locator | claim": a digit in the ID or the claim is not a locator.
    parts = item.split("|")
    return "|".join(parts[1:-1]) if len(parts) >= 3 else item


def _has_token(text: str, token: str) -> bool:
    return re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", text) is not None
