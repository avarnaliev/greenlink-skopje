"""The lexicon of the understanding phase (package D1, 25.11.2026): lexicon.toml of this package, or a file the
settings name, with the English phrases of a question for each role, operation, polarity and comparator, the words of
a period the model writes (the program reads no period of the question; review 6 of D1) with the neutral words that
may stand outside it (review 9 of D1) and the closed list of words for an open side ("today", "present"; the decision
of 27.11.2026, at least one), the words that leave an op phrase unclear and the op phrases that may name
several known ops ([ops_any], "how many"), the names of the months and quarters, the spellings of units, and the words
that bind a phrase to a date or yes/no column (a value of a yes/no column may not be both true and false). The
optional table [question_periods] holds the words of a period of the question itself, which the program reads with
sql_program_periods on (exp/p4, 29.11.2026): read apart from the phrases above, never matched by find_phrases, so a
word there may also stand in [periods].

A phrase is lower case with single spaces and has one meaning: the same phrase twice, or under two names (also among
the quarters and the units), is refused. So is a table or a name the program does not know, a month or quarter out of
range, and a month or quarter without a name. Errors are ConfigError, like the other settings.
"""

import hashlib
import re
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

from genai_skopje.config import ConfigError

LEXICON_FILE = "lexicon.toml"
# The operations the program knows; VALUE, LIST and COMPARE have no phrase of their own.
KNOWN_OPS = ("COUNT", "SUM", "AVG", "SHARE", "CHANGE", "MAX", "MIN", "VALUE", "LIST", "COMPARE")
# The comparators of a condition; "=" is the one without a phrase.
EQUALS = "="
COMPARATORS = (EQUALS, ">=", "<=", ">", "<", "between")
# The tables of phrases and the names each may hold.
_PHRASE_TABLES = {"roles": ("source", "table"), "ops": KNOWN_OPS, "polarity": ("exclude",),
                  "comparators": COMPARATORS[1:],
                  "periods": ("within", "joining", "year", "range_from", "range_to", "range_and", "since", "after",
                              "before", "until", "onwards", "neutral", "open_end")}
_BINDING_KEYS = ("date_words", "true_values", "false_values")
_UNCLEAR_KEYS = ("after", "ratio")
_YES_NO_KEYS = ("auxiliaries", "polite_requests")
_BOTH_KEYS = ("phrases",)
_FILES_KEYS = ("extensions",)
# The lists of words of [question_periods] (exp/p4, 29.11.2026), its column phrases and its sub-tables.
QUESTION_PERIOD_LISTS = ("start_inclusive", "start_exclusive", "end_inclusive", "end_exclusive", "end_unclear",
                         "start_or_within", "after_start", "after_end", "range_start", "range_join", "unclear_before",
                         "fiscal", "fiscal_end", "reference", "last_years", "year_units", "identifiers",
                         "list_join", "change_verbs", "after_year",
                         "not_year_before", "year_lead", "after_clause", "after_change", "change_number",
                         "noun_before", "clause_join")
_QUESTION_PERIOD_TEXTS = ("year_column", "date_column")
_QUESTION_PERIOD_TABLES = ("halves", "seasons", "numbers")
MAX_DECIMALS = 6
_TABLES = (*_PHRASE_TABLES, "ops_unclear", "ops_any", "months", "quarters", "units", "binding", "digraphs",
           "decimals", "yes_no", "both_phrases", "files")
# A table the lexicon may hold or leave out.
_OPTIONAL_TABLES = ("question_periods",)
# A digraph: two lower-case Latin letters; its folded form: one or more; a file extension: 2..8 alnum with a letter.
_DIGRAPH_RE = re.compile(r"[a-z]{2}")
_FOLDED_RE = re.compile(r"[a-z]+")
_EXT_RE = re.compile(r"(?=.*[a-z])[a-z0-9]{2,8}")


@dataclass(frozen=True)
class PeriodWords:
    """The words of [question_periods]: each list by its name, the halves and the numbers with their number, each
    season with its first and last month, and the column phrases of an added time condition."""
    lists: Mapping[str, tuple[str, ...]]
    halves: Mapping[str, int]
    seasons: Mapping[str, tuple[int, int]]
    numbers: Mapping[str, int]
    year_column: str
    date_column: str


@dataclass(frozen=True)
class Lexicon:
    # By table (roles, ops, polarity, comparators, periods), each name with its phrases.
    phrases: Mapping[str, Mapping[str, tuple[str, ...]]]
    # A month's name or short name with its number; a quarter's phrase with its number.
    months: Mapping[str, int]
    quarters: Mapping[str, int]
    # A spelling with the unit the data writes.
    units: Mapping[str, str]
    date_words: tuple[str, ...]
    # The values of a yes/no column that mean true, and false.
    true_values: tuple[str, ...]
    false_values: tuple[str, ...]
    # A Latin Macedonian digraph with the Latin of its Cyrillic letter ("sh" is "s", as "ш"; review 2 of D1).
    digraphs: Mapping[str, str]
    # The words that leave an op phrase without one single op: right before it, or after it in its clause (review 4).
    op_after: tuple[str, ...]
    op_ratio: tuple[str, ...]
    # An op phrase with the ops it may name, none of them for sure ("how many"; review 5 of D1).
    op_any: Mapping[str, tuple[str, ...]]
    # Literal subphase cues (package D1-P, 27.11.2026): decimal phrases, yes/no auxiliaries, both-phrases, file exts.
    decimals: Mapping[str, int]
    yes_no_auxiliaries: tuple[str, ...]
    yes_no_polite: tuple[str, ...]
    both_phrases: tuple[str, ...]
    file_extensions: tuple[str, ...]
    # The words of a period of the question (exp/p4, 29.11.2026); None when the lexicon has no [question_periods].
    question_periods: PeriodWords | None = None

    @property
    def ops(self) -> tuple[str, ...]:
        return tuple(self.phrases["ops"])


def _phrase(value: object) -> str:
    return " ".join(value.lower().split()) if isinstance(value, str) else ""


def _phrases(value: object, where: str) -> tuple[str, ...]:
    items = [_phrase(item) for item in value] if isinstance(value, list) else [""]
    if not all(items):
        raise ConfigError(f"{where} must be a list of non-empty text, not {value!r}.")
    return tuple(items)


def _numbers(table: Mapping[str, object], top: int, kind: str, where: str) -> dict[str, int]:
    numbers: dict[str, int] = {}
    for name, value in table.items():
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= top:
            raise ConfigError(f"{where} [{kind}s] {name}: a {kind} is a whole number from 1 to {top}, not {value!r}.")
        numbers[_phrase(name)] = value
    unnamed = sorted(set(range(1, top + 1)) - set(numbers.values()))
    if unnamed:
        raise ConfigError(f"{where} [{kind}s]: {kind} {', '.join(map(str, unnamed))} has no name.")
    return numbers


def _keyed(table: Mapping[str, object], keys: tuple[str, ...], where: str) -> dict[str, tuple[str, ...]]:
    """The lists of phrases of `table`, each of `keys` required and no other."""
    strange = sorted(set(table) - set(keys))
    if strange:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(strange)}.")
    return {key: _phrases(table.get(key) or None, f"{where} {key}") for key in keys}


def _op_any(table: Mapping[str, object], where: str) -> dict[str, tuple[str, ...]]:
    """Each phrase of [ops_any] with the known ops it may name (review 5 of D1, 26.11.2026)."""
    found: dict[str, tuple[str, ...]] = {}
    for phrase, ops in table.items():
        if not _phrase(phrase) or not isinstance(ops, list) or not ops or any(op not in KNOWN_OPS for op in ops):
            raise ConfigError(f"{where} [ops_any] {phrase!r}: a phrase with a list of known ops "
                              f"({', '.join(KNOWN_OPS)}), not {ops!r}.")
        found[_phrase(phrase)] = tuple(ops)
    return found


def _decimals(
    table: Mapping[str, object], where: str, claim: Callable[[str, str], None], max_decimals: int,
) -> dict[str, int]:
    """Each literal rounding phrase of [decimals] with its decimal count from 0 to `max_decimals` (D1-P, 27.11.2026)."""
    if not table:
        raise ConfigError(f"{where} [decimals] needs at least one phrase.")
    found: dict[str, int] = {}
    for raw, value in table.items():
        phrase = _phrase(raw)
        if not phrase:
            raise ConfigError(f"{where} [decimals] {raw!r}: phrase must be non-empty text.")
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= max_decimals:
            raise ConfigError(f"{where} [decimals] {raw!r}: decimals must be a whole number from 0 to "
                              f"{max_decimals}, not {value!r}.")
        claim(phrase, "decimals")
        found[phrase] = value
    return found


def _extensions(table: Mapping[str, object], where: str) -> tuple[str, ...]:
    """Each known file extension of [files] without leading dot, lower-case alphanumeric and unique."""
    items = _keyed(table, _FILES_KEYS, f"{where} [files]")["extensions"]
    seen: set[str] = set()
    for ext in items:
        if not _EXT_RE.fullmatch(ext):
            raise ConfigError(
                f"{where} [files] extensions: an extension has 2 to 8 alphanumeric characters with a letter, "
                f"not {ext!r}."
            )
        if ext in seen:
            raise ConfigError(f"{where} [files] extensions: duplicate extension {ext!r}.")
        seen.add(ext)
    return items


def _whole_numbers(table: object, top: int, where: str) -> dict[str, int]:
    """Each phrase of `table` with its whole number from 1 to `top`."""
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table.")
    found: dict[str, int] = {}
    for name, value in table.items():
        if not _phrase(name) or isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= top:
            raise ConfigError(f"{where} {name!r}: a phrase with a whole number from 1 to {top}, not {value!r}.")
        found[_phrase(name)] = value
    return found


def _period_words(table: object, where: str) -> PeriodWords:
    """The words of [question_periods]: every list non-empty text, the halves 1 or 2, the numbers 1 to 99, each season
    two months, the column phrases non-empty text, and no other key."""
    where = f"{where} [question_periods]"
    if not isinstance(table, dict):
        raise ConfigError(f"{where} must be a table.")
    strange = sorted(set(table) - {*QUESTION_PERIOD_LISTS, *_QUESTION_PERIOD_TEXTS, *_QUESTION_PERIOD_TABLES})
    if strange:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(strange)}.")
    lists = {key: _phrases(table.get(key) or None, f"{where} {key}") for key in QUESTION_PERIOD_LISTS}
    texts = {key: _phrase(table.get(key)) for key in _QUESTION_PERIOD_TEXTS}
    empty = [key for key, value in texts.items() if not value]
    if empty:
        raise ConfigError(f"{where} {empty[0]} must be non-empty text.")
    seasons: dict[str, tuple[int, int]] = {}
    for name, months in (table.get("seasons") or {}).items():
        if (not _phrase(name) or not isinstance(months, list) or len(months) != 2
                or any(isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12
                       for month in months)):
            raise ConfigError(f"{where} seasons {name!r}: a season is [first month, last month] from 1 to 12, "
                              f"not {months!r}.")
        seasons[_phrase(name)] = (months[0], months[1])
    return PeriodWords(lists, _whole_numbers(table.get("halves", {}), 2, f"{where} halves"), seasons,
                       _whole_numbers(table.get("numbers", {}), 99, f"{where} numbers"), texts["year_column"],
                       texts["date_column"])


def parse_lexicon(text: str, where: str, *, max_decimals: int = MAX_DECIMALS) -> Lexicon:
    """The lexicon in `text`; `where` names it in the errors."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{where} is not valid TOML: {error}") from error
    unknown = sorted(set(data) - set(_TABLES) - set(_OPTIONAL_TABLES))
    missing = [name for name in _TABLES if not isinstance(data.get(name), dict)]
    if unknown:
        raise ConfigError(f"{where}: unknown table(s) {', '.join(unknown)}; the lexicon has {', '.join(_TABLES)}.")
    if missing:
        raise ConfigError(f"{where}: missing table(s) {', '.join(missing)}.")
    meaning: dict[str, str] = {}

    def claim(phrase: str, owner: str) -> None:
        if phrase in meaning:
            raise ConfigError(f"{where}: duplicate phrase {phrase!r} in {owner}." if meaning[phrase] == owner
                              else f"{where}: the phrase {phrase!r} is both {meaning[phrase]} and {owner}.")
        meaning[phrase] = owner

    phrases: dict[str, dict[str, tuple[str, ...]]] = {}
    for table, names in _PHRASE_TABLES.items():
        strange = sorted(set(data[table]) - set(names))
        if strange:
            raise ConfigError(f"{where}: unknown {table} {', '.join(strange)}; known are {', '.join(names)}.")
        # Every word of a period is needed to read one (review 3 of D1, 26.11.2026).
        absent = [name for name in names if name not in data[table]] if table == "periods" else []
        if absent:
            raise ConfigError(f"{where}: missing periods {', '.join(absent)}; [periods] needs {', '.join(names)}.")
        phrases[table] = {name: _phrases(value, f"{where} [{table}] {name}") for name, value in data[table].items()}
        # A side of a period that is one word for "open" names no bound there (the decision of 27.11.2026).
        if table == "periods" and not phrases[table]["open_end"]:
            raise ConfigError(f"{where}: [periods] open_end needs at least one word.")
        for name, items in phrases[table].items():
            for item in items:
                claim(item, f"{table} {name}")
    quarters = _numbers(data["quarters"], 4, "quarter", where)
    for item in quarters:
        claim(item, "quarters")
    units: dict[str, str] = {}
    for unit, spellings in data["units"].items():
        for item in _phrases(spellings, f"{where} [units] {unit}"):
            claim(item, f"units {unit}")
            units[item] = unit
    words = _keyed(data["binding"], _BINDING_KEYS, f"{where} [binding]")
    unclear = _keyed(data["ops_unclear"], _UNCLEAR_KEYS, f"{where} [ops_unclear]")
    both = sorted(set(words["true_values"]) & set(words["false_values"]))
    if both:
        raise ConfigError(f"{where} [binding]: {', '.join(both)} is both true and false.")
    digraphs = data["digraphs"]
    bad = sorted(key for key, value in digraphs.items()
                 if not _DIGRAPH_RE.fullmatch(key) or not isinstance(value, str) or not _FOLDED_RE.fullmatch(value))
    if bad:
        raise ConfigError(f"{where} [digraphs]: {', '.join(bad)}: a digraph is two lower-case letters with one or more "
                          f"lower-case letters.")
    decimals = _decimals(data["decimals"], where, claim, max_decimals)
    yes_no = _keyed(data["yes_no"], _YES_NO_KEYS, f"{where} [yes_no]")
    for key in _YES_NO_KEYS:
        for item in yes_no[key]:
            claim(item, f"yes_no {key}")
    both_table = _keyed(data["both_phrases"], _BOTH_KEYS, f"{where} [both_phrases]")
    for item in both_table["phrases"]:
        claim(item, "both_phrases")
    extensions = _extensions(data["files"], where)
    return Lexicon(phrases, _numbers(data["months"], 12, "month", where), quarters, units, words["date_words"],
                   words["true_values"], words["false_values"], dict(digraphs), unclear["after"], unclear["ratio"],
                   _op_any(data["ops_any"], where), decimals, yes_no["auxiliaries"], yes_no["polite_requests"],
                   both_table["phrases"], extensions,
                   _period_words(data["question_periods"], where) if "question_periods" in data else None)


def lexicon_path(setting: str) -> Path | None:
    """The file the setting understand_lexicon names; None (the package's) when it is empty."""
    return Path(setting) if setting else None


def _bytes(path: Path | None) -> bytes:
    where = str(path) if path is not None else LEXICON_FILE
    try:
        return (path.read_bytes() if path is not None
                else resources.files(__package__).joinpath(LEXICON_FILE).read_bytes())
    except OSError as error:
        raise ConfigError(f"{where} cannot be read ({error.strerror or error}).") from error


def lexicon_sha256(path: Path | None = None) -> str:
    """The SHA256 of the lexicon file, for the run's hashes."""
    return hashlib.sha256(_bytes(path)).hexdigest()


def load_lexicon(path: Path | None = None, *, max_decimals: int = MAX_DECIMALS) -> Lexicon:
    """The lexicon of `path`, by default that of this package."""
    where = str(path) if path is not None else LEXICON_FILE
    raw = _bytes(path)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ConfigError(f"{where} is not UTF-8 text ({error.reason}).") from error
    return parse_lexicon(text, where, max_decimals=max_decimals)


def phrase_pattern(phrase: str) -> str:
    """A regular expression for `phrase` as whole words, with any spaces between them."""
    body = r"\s+".join(re.escape(word) for word in phrase.split())
    return rf"(?<!\w){body}" + (r"(?!\w)" if re.match(r"\w", phrase[-1]) else "")


def find_phrases(lexicon: Lexicon, text: str) -> list[tuple[str, str, int, int]]:
    """The phrases of `lexicon` in `text`, in any case, as (table, name, start, end) in order: where two overlap the
    longer wins, so "at most" is never the rank "most". The quarters and units count as tables of their own."""
    named = [(table, name, phrase) for table, names in lexicon.phrases.items()
             for name, phrases in names.items() for phrase in phrases]
    named += [("quarters", str(number), phrase) for phrase, number in lexicon.quarters.items()]
    named += [("units", unit, phrase) for phrase, unit in lexicon.units.items()]
    found = sorted(((match.start(), match.end(), table, name) for table, name, phrase in named
                    for match in re.finditer(phrase_pattern(phrase), text, re.IGNORECASE)),
                   key=lambda item: (item[0], item[0] - item[1]))
    kept: list[tuple[str, str, int, int]] = []
    for start, end, table, name in found:
        if not kept or start >= kept[-1][3]:
            kept.append((table, name, start, end))
    return kept
