"""The gold evidence of a Train or dev question as targets of the B2 measurements, and whether a pack reaches them
(#679, 19.11.2026)."""

import json

import pytest

from conftest import question_row
from genai_skopje.dataset import Question, Source, TrainExample
from genai_skopje.locators import Cell, Column, Key, Note, SheetRow
from genai_skopje.packing.model import Label
from gold import Target, reached, targets


def src(source_id: str, original: str) -> Source:
    return Source(source_id, f"sources/{source_id}__{original}", "Train", original, "City", "CC BY 4.0", 1, "ab" * 32)


SOURCES = {"SRC_b": src("SRC_b", "book.xlsx"), "SRC_t": src("SRC_t", "trees.csv"), "SRC_u": src("SRC_u", "guide.txt"),
           "SRC_v": src("SRC_v", "guide.txt")}


def example(evidence: list[str], sources: tuple[str, ...] = ("SRC_b", "SRC_t")) -> TrainExample:
    row = question_row("q1", list(sources))
    question = Question(row["ID"], row["Case_ID"], row["Domain"], row["Question"], row["Context"], sources)
    return TrainExample(question, "An answer.", tuple(evidence))


def label(source_id: str, locator: object, text: str = "") -> Label:
    return Label("E1", source_id, "file", locator, text)


def test_each_gold_locator_is_a_target_of_its_source() -> None:
    found = targets(example(["book.xlsx, sheet Data, cell C3", "book.xlsx, Notes, note 2",
                             "trees.csv, reference=TPO1", "trees.csv, species column"]), SOURCES)

    assert found == [Target("q1", ("SRC_b",), Cell("Data", "C3")), Target("q1", ("SRC_b",), Note("Notes", 2)),
                     Target("q1", ("SRC_t",), Key("reference", "TPO1")), Target("q1", ("SRC_t",), Column("species"))]


def test_an_item_without_a_known_file_is_an_unparsed_target_without_sources() -> None:
    assert targets(example(["other.xlsx, sheet Data, cell C3"]), SOURCES) == [Target("q1", (), None)]


def test_a_file_that_two_sources_share_keeps_both() -> None:
    assert targets(example(["guide.txt, line 4"], ("SRC_u", "SRC_v")), SOURCES)[0].source_ids == ("SRC_u", "SRC_v")


def test_an_example_without_evidence_has_no_targets() -> None:
    assert targets(example([]), SOURCES) == []


def test_a_cell_is_reached_only_by_its_own_cell_label_in_its_source() -> None:
    gold = Target("q1", ("SRC_b",), Cell("Data", "C3"))

    assert reached(gold, [label("SRC_b", Cell("Data", "C3"))])
    assert not reached(gold, [label("SRC_b", Cell("Data", "C4")), label("SRC_t", Cell("Data", "C3"))])
    assert not reached(gold, [])


def test_a_row_is_reached_by_its_row_or_a_cell_of_it() -> None:
    gold = Target("q1", ("SRC_b",), SheetRow("Data", 3))

    assert reached(gold, [label("SRC_b", SheetRow("Data", 3))])
    assert reached(gold, [label("SRC_b", Cell("Data", "AB3"))])
    assert not reached(gold, [label("SRC_b", Cell("Data", "AB33")), label("SRC_b", Cell("Other", "B3")),
                              label("SRC_b", SheetRow("Data", 4))])


@pytest.mark.parametrize("text, expected", [("reference: tpo1, Oak", True), ("reference: TPO1", True),
                                            ("reference: TPO12", False), ("reference: XTPO1", False),
                                            ("reference: TPO1/A", False), ("", False)])
def test_a_key_is_reached_by_its_key_or_a_whole_token_of_its_value(text: str, expected: bool) -> None:
    gold = Target("q1", ("SRC_t",), Key("reference", "TPO1"))

    assert reached(gold, [label("SRC_t", Key("reference", "OTHER"), text)]) is expected
    assert reached(gold, [label("SRC_t", Key("reference", "TPO1"))])


def test_a_column_or_note_is_reached_only_by_the_same_locator() -> None:
    assert reached(Target("q1", ("SRC_t",), Column("species")), [label("SRC_t", Column("species"))])
    assert not reached(Target("q1", ("SRC_t",), Column("species")), [label("SRC_t", Key("species", "Oak"), "Oak")])
    assert reached(Target("q1", ("SRC_b",), Note("Notes", 2)), [label("SRC_b", Note("Notes", 2))])


def test_an_unparsed_target_is_never_reached() -> None:
    assert not reached(Target("q1", (), None), [label("SRC_b", Cell("Data", "C3"))])


def test_the_label_text_of_another_source_does_not_reach_a_key() -> None:
    assert not reached(Target("q1", ("SRC_t",), Key("reference", "TPO1")), [label("SRC_b", Cell("A", "B1"), "TPO1")])


def test_evidence_items_keep_their_json_order() -> None:
    items = json.loads('["trees.csv, reference=TPO2", "trees.csv, reference=TPO1"]')

    assert [t.locator for t in targets(example(items), SOURCES)] == [Key("reference", "TPO2"), Key("reference", "TPO1")]
