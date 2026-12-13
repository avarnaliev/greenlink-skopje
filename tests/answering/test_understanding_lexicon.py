"""The lexicon of the understanding phase (package D1, 25.11.2026): the English phrases of a question mapped to roles,
operations, polarity, comparators and periods, with the months, quarters, units and binding words; a file that would
give a phrase two meanings, or a name the program does not know, is refused. Invented files."""

from importlib import resources
from pathlib import Path

import pytest

from genai_skopje.answering.lexicon import load_lexicon, parse_lexicon
from genai_skopje.config import ConfigError

PACKAGE = resources.files("genai_skopje.answering").joinpath("lexicon.toml").read_text(encoding="utf-8")


def _changed(old: str, new: str) -> str:
    assert old in PACKAGE
    return PACKAGE.replace(old, new, 1)


def _without_neutral() -> str:
    return "".join(line for line in PACKAGE.splitlines(keepends=True) if not line.startswith("neutral = "))


def _without_open_end() -> str:
    return "".join(line for line in PACKAGE.splitlines(keepends=True) if not line.startswith("open_end = "))


def test_the_package_lexicon_loads_with_the_phrases_of_the_plan() -> None:
    lexicon = load_lexicon()

    ops = lexicon.phrases["ops"]
    assert ops["COUNT"] == ("how many", "number of", "count")
    assert ops["SUM"] == ("total", "sum", "combined")
    assert ops["AVG"] == ("average", "mean")
    assert ops["SHARE"] == ("share", "proportion", "percentage of")
    assert ops["CHANGE"] == ("change", "increase", "decrease", "difference")
    assert ops["MAX"] == ("highest", "most", "largest", "top")
    assert ops["MIN"] == ("lowest", "least", "smallest")
    assert ops["VALUE"] == ops["LIST"] == ops["COMPARE"] == ()
    assert lexicon.ops == ("COUNT", "SUM", "AVG", "SHARE", "CHANGE", "MAX", "MIN", "VALUE", "LIST", "COMPARE")
    assert lexicon.phrases["roles"] == {"source": ("file", "csv", "dataset", "workbook"),
                                        "table": ("table", "sheet", "layer")}
    assert lexicon.phrases["polarity"] == {"exclude": ("excluding", "other than", "non-")}
    assert lexicon.phrases["comparators"] == {">=": ("at least",), "<=": ("at most",),
                                              ">": ("more than", "above", "over"), "<": ("less than", "below", "under"),
                                              "between": ("between",)}
    # The owner's addition of 25.11.2026: "in", "during", "for" and "of" before a month with its year, a year or a
    # quarter give its whole span; "calendar year" names a year; "from ... to" is a range, as "between ... and" is.
    # "of" joins a period to the words before it; "since", "after", "before", "until" and "by" make an open bound.
    # The words that only served the notes on a period of the question (the words of a Context that defines a fiscal or
    # school year) are gone with them (the owner's decision of 26.11.2026, review 6). "on" and "the" are back only as
    # neutral words, which may stand outside a period the model wrote (the owner's decision of 26.11.2026, "1, whole
    # text or nothing"; review 9). The words of a year of another kind ("fiscal") are gone too: a text with one is
    # never one period as a whole, so it is never read (review 10).
    assert lexicon.phrases["periods"] == {"within": ("in", "during", "for"), "joining": ("of",),
                                          "year": ("calendar year", "year"), "range_from": ("from",),
                                          "range_to": ("to",), "range_and": ("and",), "since": ("since",),
                                          "after": ("after",),
                                          "before": ("before",), "until": ("until", "by"),
                                          "onwards": ("onwards", "onward"), "neutral": ("on", "the"),
                                          "open_end": ("today", "present", "now", "the present", "to date",
                                                       "ongoing")}
    assert lexicon.months["february"] == lexicon.months["feb"] == 2
    assert lexicon.quarters["first quarter"] == lexicon.quarters["q1"] == 1
    assert lexicon.units["square metres"] == "m²"
    assert "date" in lexicon.date_words
    # A yes/no column is read with the values that mean true and false (binding, step 5).
    assert lexicon.true_values == ("true", "yes", "y", "t", "1")
    assert lexicon.false_values == ("false", "no", "n", "f", "0")
    # Latin Macedonian digraphs fold to the Latin of the Cyrillic letters (review 2 of D1, 26.11.2026).
    assert lexicon.digraphs == {"ch": "c", "sh": "s", "zh": "z", "gj": "gj", "kj": "kj", "dz": "dz", "dj": "gj"}


def test_a_file_path_loads_too(tmp_path: Path) -> None:
    path = tmp_path / "lexicon.toml"
    path.write_text(_changed('AVG = ["average", "mean"]', 'AVG = ["Average", "  mean  value "]'), encoding="utf-8")

    assert load_lexicon(path).phrases["ops"]["AVG"] == ("average", "mean value")


def test_a_duplicate_phrase_is_refused() -> None:
    with pytest.raises(ConfigError, match="duplicate phrase 'mean'"):
        parse_lexicon(_changed('AVG = ["average", "mean"]', 'AVG = ["average", "mean", "Mean"]'), "lexicon.toml")


def test_a_phrase_with_two_meanings_is_refused() -> None:
    with pytest.raises(ConfigError, match="'over' is both comparators >= and comparators >"):
        parse_lexicon(_changed('">=" = ["at least"]', '">=" = ["at least", "over"]'), "lexicon.toml")
    with pytest.raises(ConfigError, match="'top' is both ops MAX and units ha"):
        parse_lexicon(_changed('ha = ["hectare", "hectares"]', 'ha = ["hectare", "top"]'), "lexicon.toml")


def test_an_unknown_op_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown ops MEDIAN"):
        parse_lexicon(_changed('AVG = ["average", "mean"]', 'AVG = ["average"]\nMEDIAN = ["mean"]'), "lexicon.toml")


@pytest.mark.parametrize(("old", "new", "error"), [
    ("[roles]", "[rolls]", "unknown table"),
    ('between = ["between"]', 'range = ["between"]', "unknown comparators range"),
    ('range_from = ["from"]', 'range_from = ["between"]', "'between' is both comparators between and periods"),
    ('range_to = ["to"]', 'month = ["to"]', "unknown periods month"),
    ('"first quarter" = 1', '"first quarter" = 5', "quarter"),
    ("jan = 1", "jan = 13", "month"),
    ("january = 1\njan = 1\n", "", "month 1"),
    ('SUM = ["total", "sum", "combined"]', 'SUM = ["total", 3]', "list of non-empty text"),
    ('SUM = ["total", "sum", "combined"]', 'SUM = "total"', "list of non-empty text"),
    ('date_words = ["date", "day", "time"]', "date_words = []", "date_words"),
    ('date_words = ["date", "day", "time"]', 'date_words = ["date"]\ncolour_words = ["red"]', "unknown key"),
    ('ha = ["hectare", "hectares"]', 'ha = ["  "]', "list of non-empty text"),
    ('true_values = ["true", "yes", "y", "t", "1"]', 'true_values = ["true", "no"]', "both true and false"),
    ('ch = "c"', 'c = "c"', "digraph"),
    ('ch = "c"', 'ch = ""', "digraph"),
    ('ch = "c"', 'ch = 3', "digraph"),
])
def test_a_damaged_lexicon_is_refused(old: str, new: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_lexicon(_changed(old, new), "lexicon.toml")


def test_a_missing_table_is_refused() -> None:
    head, tail = PACKAGE.split("# Units as the data writes them")[0], PACKAGE.split("# Binding a phrase")[1]
    without_units = f"{head}# Binding a phrase{tail}"

    with pytest.raises(ConfigError, match=r"missing table\(s\) units"):
        parse_lexicon(without_units, "lexicon.toml")


def test_a_damaged_or_missing_file_is_refused(tmp_path: Path) -> None:
    broken = tmp_path / "broken.toml"
    broken.write_text("[ops\nCOUNT = 1", encoding="utf-8")
    latin = tmp_path / "latin.toml"
    latin.write_bytes(b"[ops]\nCOUNT = [\"\xe9\"]\n")

    with pytest.raises(ConfigError, match="not valid TOML"):
        load_lexicon(broken)
    with pytest.raises(ConfigError, match="not UTF-8"):
        load_lexicon(latin)
    with pytest.raises(ConfigError, match="cannot be read"):
        load_lexicon(tmp_path / "none.toml")


@pytest.mark.parametrize("name", ["joining", "within", "onwards"])
def test_a_lexicon_without_a_name_of_periods_is_refused(name: str) -> None:
    # Review 3 of D1 (26.11.2026): every name of [periods] is needed to read a period.
    line = next(line for line in PACKAGE.splitlines() if line.startswith(f"{name} = "))

    with pytest.raises(ConfigError, match=rf"missing periods {name}"):
        parse_lexicon(_changed(f"{line}\n", ""), "lexicon.toml")


@pytest.mark.parametrize(("name", "phrases"), [("on", '["on"]'), ("articles", '["the"]'), ("year_short", '["fy"]'),
                                               ("year_defines", '["runs"]'), ("year_relative", '["which"]'),
                                               ("other_year", '["fiscal", "school"]')])
def test_a_lexicon_with_a_word_of_the_removed_notes_on_a_period_is_refused(name: str, phrases: str) -> None:
    # The owner's decision of 26.11.2026 (review 6 of D1): these words only served the notes on a period of the
    # question, so a file that still has one is told so. The words of a year of another kind served only a check that
    # the whole-text rule made dead (review 10 of D1).
    onwards = 'onwards = ["onwards", "onward"]'

    with pytest.raises(ConfigError, match=rf"unknown periods {name}"):
        parse_lexicon(_changed(onwards, f"{onwards}\n{name} = {phrases}"), "lexicon.toml")


def test_a_lexicon_without_neutral_words_is_refused() -> None:
    # Review 9 of D1 (26.11.2026): the neutral words decide which texts are read whole.
    without = _without_neutral()

    with pytest.raises(ConfigError, match="missing periods neutral"):
        parse_lexicon(without, "lexicon.toml")


@pytest.mark.parametrize(("neutral", "error"), [
    ('"the"', "list of non-empty text"), ('["the", ""]', "list of non-empty text"),
    ('["the", "in"]', "'in' is both periods within and periods neutral"), ('["the", "The"]', "duplicate phrase 'the'"),
])
def test_a_damaged_list_of_neutral_words_is_refused(neutral: str, error: str) -> None:
    onwards = 'onwards = ["onwards", "onward"]'
    without = _without_neutral()

    with pytest.raises(ConfigError, match=error):
        parse_lexicon(without.replace(onwards, f"{onwards}\nneutral = {neutral}", 1), "lexicon.toml")


def test_the_words_that_leave_an_op_phrase_unclear_are_in_the_lexicon() -> None:
    # Review 4 of D1 (26.11.2026): "by how many" and an op phrase before a ratio name no single op.
    lexicon = load_lexicon()

    assert (lexicon.op_after, lexicon.op_ratio) == (("by",), ("speed", "rate", "density", "per"))


def test_the_op_phrases_that_may_name_several_ops_are_in_the_lexicon() -> None:
    # Review 5 of D1 (26.11.2026): "how many" asks for a count, a sum, a change or a share; it stays in [ops].
    lexicon = load_lexicon()

    assert (lexicon.op_any, lexicon.phrases["ops"]["COUNT"][0]) == (
        {"how many": ("COUNT", "SUM", "CHANGE", "SHARE")}, "how many")


@pytest.mark.parametrize("new", ['"how many" = ["COUNT", "MEDIAN"]', '"how many" = []', '"how many" = "COUNT"',
                                 '"  " = ["COUNT"]'])
def test_a_damaged_table_of_op_phrases_with_several_ops_is_refused(new: str) -> None:
    with pytest.raises(ConfigError, match=r"\[ops_any\]"):
        parse_lexicon(_changed('"how many" = ["COUNT", "SUM", "CHANGE", "SHARE"]', new), "lexicon.toml")


@pytest.mark.parametrize(("old", "new", "error"), [
    ('after = ["by"]', 'after = []', r"\[ops_unclear\] after"),
    ('after = ["by"]', 'before = ["by"]', r"\[ops_unclear\]: unknown key\(s\) before"),
    ('ratio = ["speed", "rate", "density", "per"]', 'ratio = "per"', r"\[ops_unclear\] ratio"),
])
def test_a_damaged_table_of_unclear_op_words_is_refused(old: str, new: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_lexicon(_changed(old, new), "lexicon.toml")


# The decision of 27.11.2026: a side of the model's period that is one word for "open" ("today", "present") names no
# bound there, as an empty side does. The words are a closed list of the lexicon, each with one meaning.

def test_a_lexicon_without_open_end_words_is_refused() -> None:
    with pytest.raises(ConfigError, match="missing periods open_end"):
        parse_lexicon(_without_open_end(), "lexicon.toml")


@pytest.mark.parametrize(("open_end", "error"), [
    ("[]", r"\[periods\] open_end needs at least one word"), ('"today"', "list of non-empty text"),
    ('["today", ""]', "list of non-empty text"), ('["today", "  "]', "list of non-empty text"),
    ('["today", "Today"]', "duplicate phrase 'today'"),
    ('["today", "since"]', "'since' is both periods since and periods open_end"),
    ('["today", "the"]', "'the' is both periods open_end and periods neutral"),
    ('["today", "q1"]', "'q1' is both periods open_end and quarters"),
    ('["today", "hectare"]', "'hectare' is both periods open_end and units ha"),
])
def test_a_damaged_list_of_open_end_words_is_refused(open_end: str, error: str) -> None:
    onwards = 'onwards = ["onwards", "onward"]'
    without = _without_open_end()

    with pytest.raises(ConfigError, match=error):
        parse_lexicon(without.replace(onwards, f"{onwards}\nopen_end = {open_end}", 1), "lexicon.toml")


# Package D1-P (27.11.2026): literal phrases for [decimals], [yes_no] and [both_phrases] live in lexicon.toml.

def test_the_subphase_literal_tables_load_without_changing_existing_fields() -> None:
    lexicon = load_lexicon()

    assert lexicon.decimals["no decimals"] == 0
    assert lexicon.decimals["0 d.p."] == 0
    assert lexicon.decimals["zero decimals"] == 0
    assert lexicon.decimals["to the nearest integer"] == 0
    assert lexicon.decimals["to one decimal place"] == 1
    assert lexicon.decimals["1 d.p."] == 1
    assert lexicon.decimals["to two decimal places"] == 2
    assert lexicon.decimals["two decimals"] == 2
    assert lexicon.decimals["2 d.p."] == 2
    assert lexicon.decimals["to three decimal places"] == 3
    assert lexicon.decimals["to the nearest thousandth"] == 3
    assert lexicon.decimals["4 d.p."] == 4
    assert lexicon.decimals["four decimals"] == 4
    assert lexicon.decimals["to five decimal places"] == 5
    assert lexicon.decimals["5 decimals"] == 5
    assert lexicon.decimals["5 d.p."] == 5
    assert lexicon.decimals["to six decimal places"] == 6
    assert lexicon.decimals["6 decimals"] == 6
    assert lexicon.decimals["6 d.p."] == 6
    assert set(lexicon.decimals.values()) == {0, 1, 2, 3, 4, 5, 6}
    assert all(ext in lexicon.file_extensions for ext in ("csv", "geojson", "xlsx", "jp2", "7z", "db3"))
    assert lexicon.yes_no_auxiliaries[:6] == ("is", "are", "was", "were", "do", "does")
    assert "didn't" in lexicon.yes_no_auxiliaries and "can" in lexicon.yes_no_auxiliaries
    assert lexicon.yes_no_polite == ("can you", "could you", "will you", "would you")
    assert lexicon.both_phrases == (
        "give both", "state both", "report both", "provide both", "include both", "show both", "list both",
    )


@pytest.mark.parametrize(("old", "new", "error"), [
    ('"no decimals" = 0', '"no decimals" = -1', r"\[decimals\].*0 to 6"),
    ('"no decimals" = 0', '"no decimals" = 7', r"\[decimals\].*0 to 6"),
    ('"no decimals" = 0', '"no decimals" = true', r"\[decimals\].*0 to 6"),
    ('"no decimals" = 0', '"no decimals" = "0"', r"\[decimals\].*0 to 6"),
    ('"no decimals" = 0', '"   " = 0', r"\[decimals\]"),
    ('"no decimals" = 0', '"no decimals" = 0\n"No  Decimals" = 0', "duplicate phrase 'no decimals'"),
    ('"no decimals" = 0', '"total" = 0', "'total' is both ops SUM and decimals"),
    ('polite_requests = ["can you", "could you", "will you", "would you"]', "polite_requests = []",
     r"\[yes_no\] polite_requests"),
    ('polite_requests = ["can you", "could you", "will you", "would you"]',
     'polite_requests = ["can you"]\nextra = ["please"]', r"\[yes_no\]: unknown key\(s\) extra"),
    ('polite_requests = ["can you", "could you", "will you", "would you"]',
     'polite_requests = ["is"]', "'is' is both yes_no auxiliaries and yes_no polite_requests"),
    ('phrases = ["give both", "state both", "report both", "provide both", "include both", "show both", "list both"]',
     "phrases = []", r"\[both_phrases\] phrases"),
    ('phrases = ["give both", "state both", "report both", "provide both", "include both", "show both", "list both"]',
     'phrases = ["give both"]\nother = ["both"]', r"\[both_phrases\]: unknown key\(s\) other"),
    ('phrases = ["give both", "state both", "report both", "provide both", "include both", "show both", "list both"]',
     'phrases = ["hectare"]', "'hectare' is both units ha and both_phrases"),
    ('extensions = ["csv", "tsv"', 'extensions = [".csv", "tsv"', r"\[files\] extensions"),
    ('extensions = ["csv", "tsv"', 'extensions = ["csv", "CSV", "tsv"', r"duplicate extension 'csv'"),
])
def test_damaged_subphase_literal_tables_are_refused(old: str, new: str, error: str) -> None:
    with pytest.raises(ConfigError, match=error):
        parse_lexicon(_changed(old, new), "lexicon.toml")


def test_custom_max_decimals_limit_is_enforced() -> None:
    with pytest.raises(ConfigError, match="0 to 4"):
        load_lexicon(max_decimals=4)


def test_an_empty_decimals_table_is_refused() -> None:
    head, tail = PACKAGE.split("[decimals]\n")[0], PACKAGE.split("# Auxiliary verbs")[1]

    with pytest.raises(ConfigError, match=r"\[decimals\] needs at least one phrase"):
        parse_lexicon(f"{head}[decimals]\n\n# Auxiliary verbs{tail}", "lexicon.toml")
