import csv

import pytest

from genai_skopje.readers.tables import sniff_table
from readerfixtures import DEFAULTS


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"], ids=["comma", "semicolon", "tab", "pipe"])
def test_each_configured_delimiter_is_found(delimiter: str) -> None:
    text = "\n".join(delimiter.join(row) for row in (["stop_id", "name", "lat"], ["1", "Centar", "41.99"],
                                                     ["2", "Aerodrom", "41.98"])) + "\n"

    assert sniff_table(text, DEFAULTS) == delimiter


def test_a_quoted_delimiter_and_a_quoted_line_end_belong_to_the_field() -> None:
    text = 'name;note\nOak;"tall; old"\nElm;"line one\nline two"\nAsh;young\n'

    assert sniff_table(text, DEFAULTS) == ";"


def test_the_delimiter_that_gives_more_columns_wins() -> None:
    assert sniff_table("a;b;c,d\n1;2;3,4\n", DEFAULTS) == ";"
    # A tie goes to the delimiter configured first.
    assert sniff_table("a,b;c\n1,2;3\n", DEFAULTS) == ","


@pytest.mark.parametrize("text", [
    "Trees, parks and lawns are counted.\nThe city, in 2024, planted more.\nNo comma here.\n",
    "name\nOak\nElm\n",
    "name,height\n",
    "",
], ids=["prose-with-commas", "one-column", "header-only", "empty"])
def test_text_that_is_not_a_table_gives_none(text: str) -> None:
    assert sniff_table(text, DEFAULTS) is None


@pytest.mark.parametrize("header", ["name,,height", "name,name,height", "name, ,height"],
                         ids=["empty-name", "repeated-name", "blank-name"])
def test_a_txt_header_needs_distinct_names(header: str) -> None:
    text = f"{header}\nOak,x,12\nElm,y,9\n"

    assert sniff_table(text, DEFAULTS, strict_header=True) is None
    assert sniff_table(text, DEFAULTS) == ","


def test_a_field_over_the_csv_module_limit_means_not_this_delimiter() -> None:
    previous = csv.field_size_limit(10)
    try:
        assert sniff_table("a;b\n" + "x" * 20 + ";1\n2;3\n", DEFAULTS) is None
    finally:
        csv.field_size_limit(previous)


def test_a_window_that_cuts_the_last_record_ignores_it() -> None:
    text = "name,height\nOak,12\nElm"

    assert sniff_table(text, DEFAULTS) is None
    assert sniff_table(text, DEFAULTS, complete=False) == ","
