"""Round 4 of the inventory family: the readers of the metadata and the documents, the sentence limit of the rules, and
the settings that replaced fixed words and numbers (blank characters, code words, turns, coordinate letters)."""

import json
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.config import ConfigError
from genai_skopje.inventory import docs
from genai_skopje.inventory.provider import InventoryProvider
from invfixtures import folder, question, settings
from packing.packingfixtures import data_folder


def over(root: Path, rows: list[dict], text: str, **answering: object):
    data_dir, sources = folder(root, data=rows, meta=None, doc=None)
    return InventoryProvider().recognize(question(text, ("DATA",)), sources, data_dir, (), settings(**answering))


# The readers of the metadata and of the documents.

def test_the_metadata_reader_takes_a_package_response_and_nothing_else(tmp_path: Path) -> None:
    def write(name: str, document: object) -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    good = write("a.json", {"result": {"title": "T", "notes": "N"}})
    assert docs.read_metadata(good, 10_000) == {"title": "T", "notes": "N"}
    assert docs.read_metadata(write("b.json", {"result": {"resources": []}}), 10_000) == {"resources": []}
    assert docs.read_metadata(write("c.json", {"result": {"other": 1}}), 10_000) is None
    assert docs.read_metadata(write("d.json", {"title": "T"}), 10_000) is None
    assert docs.read_metadata(write("e.json", [1, 2]), 10_000) is None
    assert docs.read_metadata(write("f.json", {"result": [1]}), 10_000) is None
    (tmp_path / "g.json").write_text("{broken", encoding="utf-8")
    assert docs.read_metadata(tmp_path / "g.json", 10_000) is None
    assert docs.read_metadata(tmp_path / "none.json", 10_000) is None


def test_the_metadata_reader_refuses_a_file_over_the_byte_limit_at_the_boundary(tmp_path: Path) -> None:
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"result": {"title": "T"}}), encoding="utf-8")
    size = path.stat().st_size
    assert docs.read_metadata(path, size) == {"title": "T"}
    assert docs.read_metadata(path, size - 1) is None


def test_the_document_reader_takes_md_and_txt_only_and_lines_in_order(tmp_path: Path) -> None:
    data, sources = data_folder(tmp_path, {"A": ("a.md", b"one\ntwo\n"), "B": ("b.TXT", b"three"),
                                           "C": ("c.csv", b"x,y\n"), "D": ("d.json", b"{}"), "E": ("e", b"plain")})
    assert docs.read_doc(sources["A"], data, 1000).lines == ("one", "two")
    assert docs.read_doc(sources["B"], data, 1000).lines == ("three",)
    assert [docs.read_doc(sources[key], data, 1000) for key in "CDE"] == [None, None, None]
    assert docs.read_doc(sources["A"], data, 1000).tag == "doc:A"


def test_the_document_reader_refuses_a_file_over_the_byte_limit_and_a_missing_file(tmp_path: Path) -> None:
    data, sources = data_folder(tmp_path, {"A": ("a.md", b"12345678")})
    assert docs.read_doc(sources["A"], data, 8) is not None
    assert docs.read_doc(sources["A"], data, 7) is None
    (data / sources["A"].file).unlink()
    assert docs.read_doc(sources["A"], data, 1000) is None


def test_the_document_reader_replaces_bytes_that_are_not_utf8_and_drops_a_byte_order_mark(tmp_path: Path) -> None:
    data, sources = data_folder(tmp_path, {"A": ("a.txt", b"\xef\xbb\xbfcaf\xe9 open\nnext\n")})
    assert docs.read_doc(sources["A"], data, 1000).lines == ("caf\ufffd open", "next")


# The sentence limit of the rules.

PARAGRAPH = ("The Cond field is typed by hand. A value of only spaces is blank. Blank values are not counted.\n"
             "The Cond column is checked yearly.\n\nThe Memo field is optional.\n")


def _rules(tmp_path: Path, limit: int) -> list[str]:
    data_dir, sources = folder(tmp_path, doc=PARAGRAPH, meta=None)
    rec = InventoryProvider().recognize(question("How many Cond entries are blank?", ("DATA", "DOC")), sources,
                                        data_dir, (), settings(inventory_rules_sentences=limit))
    return [fact.sentence for fact in rec.facts_for("rules", "What does Cond say?", None, 8)]


def test_the_rules_are_cut_at_the_setting_and_the_follow_on_sentence_only_fits_inside_it(tmp_path: Path) -> None:
    one = _rules(tmp_path / "1", 1)
    two = _rules(tmp_path / "2", 2)
    three = _rules(tmp_path / "3", 3)
    assert one == ["The documents say: The Cond field is typed by hand."]
    assert two == ["The documents say: The Cond field is typed by hand.",
                   "The documents say: A value of only spaces is blank."]
    assert len(three) == 3 and three[:2] == two
    assert three[2] == "The documents say: The Cond column is checked yearly."


# The blank characters.

def _rows(cond: list) -> list[dict]:
    return [{"Id": n, "Cond": cond[n % len(cond)]} for n in range(24)]


def test_the_characters_that_make_a_value_blank_are_a_setting(tmp_path: Path) -> None:
    rows = _rows(["Sound", "\t", " ", ""])
    default = over(tmp_path / "a", rows, "Is Cond blank?").facts_for("blank", "Is Cond blank?", None, 8)[0].sentence
    assert "2 null values" not in default and "12 blank values" in default
    assert "6 exactly empty, 6 only strip characters" in default
    wide = over(tmp_path / "b", rows, "Is Cond blank?", inventory_blank_strip_chars=" \t")
    assert "18 blank values" in wide.facts_for("blank", "Is Cond blank?", None, 8)[0].sentence
    assert wide.inventory.strip == " \t"


def test_the_blank_characters_also_decide_the_values_a_part_can_name(tmp_path: Path) -> None:
    rows = [{"Id": n, "Cond": "\tSound" if n % 2 else "Worn\t"} for n in range(24)]
    wide = over(tmp_path / "a", rows, "Is Cond blank?", inventory_blank_strip_chars=" \t")
    assert wide.inventory.distinct_text("Cond") == {"Sound": 12, "Worn": 12}
    narrow = over(tmp_path / "b", rows, "Is Cond blank?")
    assert narrow.inventory.distinct_text("Cond") == {"\tSound": 12, "Worn\t": 12}


def test_the_blank_characters_setting_keeps_its_spaces_and_may_not_be_empty(tmp_path: Path) -> None:
    config = tmp_path / "config.local.toml"
    config.write_text('[answering]\ninventory_blank_strip_chars = " \\t"\n', encoding="utf-8")
    assert load_answering_settings(config).inventory_blank_strip_chars == " \t"
    config.write_text('[answering]\ninventory_blank_strip_chars = ""\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_answering_settings(config)


# The code words, the turns and the coordinate letters.

def _codes(tmp_path: Path, text: str, **answering: object):
    rows = [{"Id": n, "Grade": n % 4, "Size": n + 0.5} for n in range(30)]
    return over(tmp_path, rows, text, **answering)


def test_the_words_that_make_a_field_and_a_number_an_equality_are_a_setting(tmp_path: Path) -> None:
    from genai_skopje.inventory.entities import Comparison
    for index, word in enumerate(("code", "class", "level", "band", "category")):
        found = _codes(tmp_path / str(index), f"Grade {word} 2 in Size")
        assert found._entities(f"Grade {word} 2").comparisons == (Comparison("Grade", "=", 2),)
    other = _codes(tmp_path / "x", "Grade tier 2 and Grade code 2 in Size", inventory_code_words=("tier",))
    assert other._entities("Grade tier 2 and Grade code 2").comparisons == (Comparison("Grade", "=", 2),)
    assert _codes(tmp_path / "y", "Grade tier 2 in Size")._entities("Grade tier 2").comparisons == ()


def test_the_facts_taken_by_turns_are_a_setting(tmp_path: Path) -> None:
    default = _codes(tmp_path / "a", "the highest Size")
    one = _codes(tmp_path / "b", "the highest Size", inventory_sheet_turns=1)
    assert len(default.facts(None)) == 2 and len(one.facts(None)) == 1


def test_the_least_letters_of_a_coordinate_word_are_a_setting(tmp_path: Path) -> None:
    rows = [{"Id": n, "Lat_zone": f"z{n}", "Size": n + 0.5} for n in range(25)]
    default = over(tmp_path / "a", rows, "Size").facts_for("dataset", "columns", None, 8)[1].sentence
    assert default == "The export has these columns that look like coordinate or geometry fields: Lat_zone."
    longer = over(tmp_path / "b", rows, "Size", inventory_coordinate_min_letters=4).facts_for("dataset", "columns", None, 8)
    # When Lat_zone is below the min-letter threshold, no unverified negative coordinate conclusion is emitted.
    assert len(longer) == 1 and longer[0].name == "columns of the export"
