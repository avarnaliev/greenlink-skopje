"""The document layer of the codetables family, on invented documents: a register of park benches."""

import hashlib
import json
from pathlib import Path

from pdffixtures import text_pdf

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.codetables.docs import (DocText, code_lists, definitions, find_definitions, fold, fold_words,
                                       lines_with, named_in, numbered_names, read_doc)

SETTINGS = load_reader_settings()
# Function words of the languages of the invented documents, as the settings give them to code_lists.
MARKS = ("=", ":", "for", "pour")
JOINS = ("and", "et")

PDF_PAGES = [
    ["Registre des bancs - page 1", "KIND : type de banc. S pour Simple", "D pour Double,", "Width_cm : largeur en cm.",
     "Les valeurs sont des nombres entiers."],
    ["Registre des bancs - page 2", "du mobilier, mesurée sur le dossier.", "Date_painted : date de la peinture.",
     "District : quartier du banc.", "Riverside (12)", "Old Mill (7)"],
    ["Registre des bancs - page 3", "Upper Ford(12)", "Sérié brisquée * Quartier de la ville"],
]


def write(data_dir: Path, name: str, raw: bytes, source_id: str = "S1") -> Source:
    path = data_dir / "sources" / f"{source_id}__{name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return Source(source_id, f"sources/{source_id}__{name}", "test", name, "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


def doc(*pages: list[str]) -> DocText:
    return DocText("D1", "d.txt", tuple(tuple(page) for page in pages))


def test_fold_removes_accents_case_and_typography():
    assert fold("L’Îlot – Wexmoor ÉTÉ") == "l'ilot - wexmoor ete"
    assert fold("œuvre") == "oeuvre"


def test_fold_words_split_on_everything_else():
    assert fold_words("Pt_X") == ("pt", "x")
    assert fold_words("L’Îlot-Wexmoor") == ("l", "ilot", "wexmoor")
    assert fold_words("  ... ") == ()


def test_named_in_whole_words_longest_first_each_once():
    text = "The bench in Upper Ford and one at the Old Mill, near Riverside; nothing at Rivers."
    found = named_in(text, ["Riverside", "Old Mill", "Upper-Ford", "Rivers", "Riverside", "Mill Pond", "Old"])
    assert found == ["Riverside", "Upper-Ford", "Old Mill", "Rivers"]
    # "Old" has three letters: skipped; "Riv" would not match a part of a word.
    assert named_in(text, ["Old", "Riv"]) == []
    assert named_in(text, ["Old"], min_chars=3) == ["Old"]


def test_named_in_separators_and_accents_do_not_matter():
    assert named_in("upper / ford and l'îlot", ["Upper Ford", "L'Ilot"]) == ["Upper Ford", "L'Ilot"]
    assert named_in("anything", []) == []
    assert named_in("", ["Riverside"]) == []


def test_read_doc_pdf_drops_running_lines_and_keeps_page_breaks(tmp_path):
    source = write(tmp_path, "lexicon_bancs.pdf", text_pdf(PDF_PAGES))
    result = read_doc(tmp_path, source, SETTINGS)
    assert result is not None and result.source_id == "S1" and result.file == source.file
    assert len(result.pages) == 3
    assert all("page" not in line for page in result.pages for line in page)
    assert result.pages[1][0] == "du mobilier, mesurée sur le dossier."


def test_read_doc_pdf_definition_continues_over_the_page_break(tmp_path):
    result = read_doc(tmp_path, write(tmp_path, "d.pdf", text_pdf(PDF_PAGES)), SETTINGS)
    defs = definitions(result)
    assert [d.field for d in defs] == ["KIND", "Width_cm", "Date_painted", "District", "Sérié brisquée"]
    width = find_definitions(defs, "width cm")[0]
    assert (width.page, width.line) == (1, 3)
    assert width.text == ("largeur en cm. Les valeurs sont des nombres entiers. du mobilier, mesurée sur le dossier.")
    assert numbered_names(result)[0].page == 2


def test_read_doc_json_catalogue(tmp_path):
    catalogue = {"title": "Park benches", "result": {"resources": [
        {"format": "CSV", "size": 1200, "description": "- `KIND` (text) : kind of bench\n- `Width_cm` (integer) :"
                                                       " width in cm,\n  measured on the backrest\n\n\nNotes follow."},
        {"format": "PDF", "description": "Data dictionary"}]}}
    result = read_doc(tmp_path, write(tmp_path, "index_bancs.json", json.dumps(catalogue).encode()), SETTINGS)
    assert result is not None and len(result.pages) == 1
    lines = result.pages[0]
    assert "title: Park benches" in lines and "size: 1200" in lines and "- `KIND` (text) : kind of bench" in lines
    defs = definitions(result)
    assert find_definitions(defs, "kind")[0].text == "kind of bench"
    assert find_definitions(defs, "WIDTH_CM")[0].text == "width in cm, measured on the backrest"
    # The definition stops at two blank lines.
    assert "Notes follow" not in find_definitions(defs, "width_cm")[0].text


def test_read_doc_text_markdown_and_other_formats(tmp_path):
    text = write(tmp_path, "notes.txt", "KIND : type of bench\nSEAT_NO : number of seats\n".encode(), "T1")
    assert [d.field for d in definitions(read_doc(tmp_path, text, SETTINGS))] == ["KIND", "SEAT_NO"]
    markdown = write(tmp_path, "notes.md", "# Benches\n\n- Width_cm : width\n".encode(), "T2")
    assert "- Width_cm : width" in read_doc(tmp_path, markdown, SETTINGS).pages[0]
    csv_source = write(tmp_path, "benches.csv", b"KIND,SEAT_NO\nS,3\nD,5\n", "T3")
    assert read_doc(tmp_path, csv_source, SETTINGS) is None
    assert read_doc(tmp_path, write(tmp_path, "bad.pdf", b"%PDF-1.4 not really", "T4"), SETTINGS) is None
    assert read_doc(tmp_path, write(tmp_path, "bad.json", b'{"a": ', "T5"), SETTINGS) is None
    missing = Source("T6", "sources/T6__none.pdf", "test", "none.pdf", "pub", "CC0", 3, "00" * 32)
    assert read_doc(tmp_path, missing, SETTINGS) is None


def test_definitions_shapes():
    lines = ["Intro text without a definition", "KIND : type of bench", "- SEAT_NO : number of seats",
             "- `Width_cm` (integer, optional) : width", "in centimetres", "Sérié brisquée * the district",
             "of the bench", "Date de peinture *", "year only", "See http://example.org/x for more", "2 * 3"]
    defs = definitions(doc(lines))
    assert [(d.field, d.text, d.line) for d in defs] == [
        ("KIND", "type of bench", 2), ("SEAT_NO", "number of seats", 3), ("Width_cm", "width in centimetres", 4),
        ("Sérié brisquée", "the district of the bench", 6),
        ("Date de peinture", "year only See http://example.org/x for more 2 * 3", 8)]


def test_definition_ends_at_two_blank_lines_not_at_one():
    defs = definitions(doc(["KIND : type", "", "of bench", "", "", "stray words", "SEAT_NO : seats"]))
    assert [(d.field, d.text) for d in defs] == [("KIND", "type of bench"), ("SEAT_NO", "seats")]


def test_value_lines_belong_to_the_definition():
    defs = definitions(doc(["Level : the floor of the bench seat,", "Gazebel,", "Q = Quorb,", "Plinthe", "Next : x"]))
    assert defs[0].text == "the floor of the bench seat, Gazebel, Q = Quorb, Plinthe"
    assert len(defs) == 2


def test_find_definitions_ignores_case_accents_underscores_and_spaces():
    defs = definitions(doc(["Date_painted : a", "Sérié_bri : b", "Date_Painted : c"]))
    assert [d.text for d in find_definitions(defs, "date painted")] == ["a", "c"]
    assert [d.text for d in find_definitions(defs, "SERIE BRI")] == ["b"]
    assert find_definitions(defs, "") == []
    assert find_definitions(defs, "colour") == []


def test_code_lists_both_shapes():
    defs = definitions(doc([
        "Side : le flanc du banc. S pour Sorbique", "R pour Riverside et", "O pour Old Mill",
        "Zone : zone. N = North, S = South, E = East.",
        "Lonely : A = only one",
        "Kind : 1: Single bench; 2: Double bench",
        "Plain : no codes here, just words"]))
    lists = code_lists(defs, MARKS, JOINS)
    assert [(c.field, c.codes) for c in lists] == [
        ("Side", (("S", "Sorbique"), ("R", "Riverside"), ("O", "Old Mill"))),
        ("Zone", (("N", "North"), ("S", "South"), ("E", "East"))),
        ("Kind", (("1", "Single bench"), ("2", "Double bench")))]
    assert lists[0].page == 1
    assert code_lists(defs, marks=("=",), joins=JOINS)[0].field == "Zone"
    assert code_lists(defs, marks=(), joins=JOINS) == []


def test_code_lists_over_a_page_break():
    defs = definitions(doc(["Side : flanc. S pour Sorbique"], ["R pour Riverside"]))
    assert code_lists(defs, MARKS, JOINS)[0].codes == (("S", "Sorbique"), ("R", "Riverside"))


def test_numbered_names_keep_a_shared_code():
    names = numbered_names(doc(["Riverside (12)", "Old Mill(7)", "L'Îlot-Wexmoor / Quorb (12)", "Not a name 12 (x)",
                                "(5)", "Page 3 (4)", "  Upper Ford (7)  "], ["Last-Stop (100)"]))
    assert [(n.name, n.code, n.page, n.line) for n in names] == [
        ("Riverside", "12", 1, 1), ("Old Mill", "7", 1, 2), ("L'Îlot-Wexmoor / Quorb", "12", 1, 3),
        ("Upper Ford", "7", 1, 7), ("Last-Stop", "100", 2, 1)]


def test_lines_with_folded_words():
    document = doc(["Benches of the Old Mill district", "Upper Ford: 4 benches"], ["Été painted bench"])
    assert [(m.page, m.line, m.text) for m in lines_with(document, ["old", "BENCHES"])] == [
        (1, 1, "Benches of the Old Mill district")]
    assert [(m.page, m.line) for m in lines_with(document, ["bench"])] == [(2, 1)]
    assert [m.text for m in lines_with(document, ["ete"])] == ["Été painted bench"]
    assert lines_with(document, []) == []
    assert lines_with(document, ["upper ford"])[0].line == 2


def test_read_doc_strips_control_and_private_use_characters(tmp_path):
    pages = [["Side : flanc. S pour Sorbique\x02", "R pour Riverside\x02"], ["\ue000 Upper Ford (3)\u200b"]]
    result = read_doc(tmp_path, write(tmp_path, "d.pdf", text_pdf(pages, cyrillic=True)), SETTINGS)
    assert result is not None and any("Upper Ford" in line for line in result.pages[1])
    assert all(c.isprintable() for page in result.pages for line in page for c in line)
    text = write(tmp_path, "n.txt", "Side : flanc. S pour Sorbique\x02\nR pour Riverside\x07\n".encode(), "T1")
    assert code_lists(definitions(read_doc(tmp_path, text, SETTINGS)), MARKS, JOINS)[0].codes == (("S", "Sorbique"), ("R", "Riverside"))


def test_code_list_meanings_lose_control_characters():
    defs = definitions(doc(["Side : S pour Sorbique\x02, R pour River\ue001side\u00ad, X pour \x02"]))
    assert code_lists(defs, MARKS, JOINS)[0].codes == (("S", "Sorbique"), ("R", "Riverside"))


def test_numbered_names_skip_leading_bullets_and_symbols():
    names = numbered_names(doc(["\ue000 Riverside (12)", "\u2022 Old Mill(7)", "- \u2013 Some-Long-Name(7)",
                                "   Upper Ford (3)"]))
    assert [(n.name, n.code) for n in names] == [("Riverside", "12"), ("Old Mill", "7"), ("Some-Long-Name", "7"),
                                                  ("Upper Ford", "3")]


def test_repeated_sub_attribute_is_appended_to_the_previous_definition():
    defs = definitions(doc(["Width_cm : the width", "Unit : metres", "Seat_no : seats", "Unit : pieces",
                            "of seats", "Unit : alone, after a gap"]))
    assert [(d.field, d.text) for d in defs] == [("Width_cm", "the width Unit : metres"),
                                                 ("Seat_no", "seats Unit : pieces of seats Unit : alone, after a gap")]
    # A label that once follows a gap is a definition everywhere.
    kept = definitions(doc(["Width_cm : the width", "Unit : metres", "", "", "Unit : pieces"]))
    assert [d.field for d in kept] == ["Width_cm", "Unit", "Unit"]
    # A label that occurs once is a definition.
    assert [d.field for d in definitions(doc(["Width_cm : w", "Unit : metres"]))] == ["Width_cm", "Unit"]


def test_markdown_and_form_listings_are_never_sub_attributes():
    defs = definitions(doc(["- `Width_cm` (integer) : the width", "- `Width_cm` (integer) : the width again",
                            "Unit * metres", "Seat_no : seats", "Unit * pieces"]))
    assert [(d.field, d.text) for d in defs] == [
        ("Width_cm", "the width"), ("Width_cm", "the width again"), ("Unit", "metres"),
        ("Seat_no", "seats"), ("Unit", "pieces")]


def test_the_marks_and_the_joining_words_come_from_the_parameters():
    defs = definitions(doc(["Side : flanc. S para Sorbique y R para Rolv, X für Xan und Y für Yel"]))
    assert code_lists(defs) == []
    found = code_lists(defs, marks=("para", "für"), joins=("y", "und"))
    assert found[0].codes == (("S", "Sorbique"), ("R", "Rolv"), ("X", "Xan"), ("Y", "Yel"))
    # Without the joining words the meaning keeps its conjunction.
    assert code_lists(defs, marks=("para",))[0].codes[0] == ("S", "Sorbique y")
