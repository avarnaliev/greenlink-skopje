"""Rows of a table in the pack (package V2 plan, step 8, 16.11.2026): the columns once per source, each row as CSV."""

from pathlib import Path

from genai_skopje.locators import Header, Key, Row
from genai_skopje.packing import pack
from genai_skopje.packing.model import Label
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, hit, question, result, src, store

LAMPS, POLES = src("SRC_t", "lamps.csv"), src("SRC_z", "poles.csv")
SOURCES = {"SRC_t": LAMPS, "SRC_z": POLES}
READERS = {"SRC_t": "table", "SRC_z": "table"}


def row(number: int, reference: str, kind: str, remark: str = "") -> Piece:
    fields = (("reference", reference), ("kind", kind), ("remark", remark))
    return Piece(Row(number), "\n".join(f"{n}: {v}" for n, v in fields if v), fields)


def packed_text(tmp_path: Path, hits: list, source_ids: tuple[str, ...] = ("SRC_t", "SRC_z")):
    q = question(source_ids)
    with store(tmp_path) as opened:
        return pack(q, result(q, SOURCES, hits, READERS), SOURCES, store=opened, settings=COUNTING)


def test_the_columns_are_given_once_per_source_and_each_row_as_csv(tmp_path: Path) -> None:
    hits = [hit(LAMPS, row(3, "LMP101", "Sodium, warm white")), hit(POLES, row(1, "PL-7/B2", "", "Pole")),
            hit(LAMPS, row(4, "LMP102", "LED", 'said "old"'))]

    packed = packed_text(tmp_path, hits)

    assert packed.evidence_text == (
        "S1 lamps.csv columns: reference,kind,remark\n"
        '[E1] S1 row 3: LMP101,"Sodium, warm white",\n'
        "S2 poles.csv columns: reference,kind,remark\n"
        "[E2] S2 row 1: PL-7/B2,,Pole\n"
        '[E3] S1 row 4: LMP102,LED,"said ""old"""\n')
    assert packed.labels["E2"] == Label("E2", "SRC_z", "poles.csv", Row(1), "PL-7/B2,,Pole")


def test_a_row_found_by_its_key_is_cited_by_the_key(tmp_path: Path) -> None:
    packed = packed_text(tmp_path, [hit(LAMPS, row(3, "LMP101", "Neon"), Key("reference", "LMP101"))])

    assert "[E1] S1 reference=LMP101: LMP101,Neon,\n" in packed.evidence_text
    assert packed.labels["E1"].locator == Key("reference", "LMP101")


def test_a_row_of_new_columns_gives_its_columns_again(tmp_path: Path) -> None:
    longer = Piece(Row(5), "reference: LMP103", (("reference", "LMP103"), ("kind", "Gas"), ("remark", ""),
                                                 ("column 4", "extra")))

    packed = packed_text(tmp_path, [hit(LAMPS, row(3, "LMP101", "Neon")), hit(LAMPS, longer)])

    assert packed.evidence_text.count("columns:") == 2
    assert "S1 lamps.csv columns: reference,kind,remark,column 4\n[E2] S1 row 5: LMP103,Gas,,extra\n" in (
        packed.evidence_text)


def test_a_row_of_a_large_table_without_fields_and_the_header_are_given_as_text(tmp_path: Path) -> None:
    hits = [hit(LAMPS, Piece(Row(9), "reference: LMP109\nkind: Arc")), hit(LAMPS, Piece(Header(), "reference; kind"))]

    packed = packed_text(tmp_path, hits)

    assert packed.evidence_text == ("[E1] S1 lamps.csv, row 9\nreference: LMP109\nkind: Arc\n"
                                    "[E2] S1 lamps.csv, header\nreference; kind\n")


def test_a_row_in_two_parts_is_given_by_the_fields_of_its_first_part(tmp_path: Path) -> None:
    # Review round 6, 16.11.2026: the head of a place is the part that does not go on from another, whatever the
    # order of the hits.
    rest = Piece(Row(3), "remark: more", continued=True)

    packed = packed_text(tmp_path, [hit(LAMPS, rest), hit(LAMPS, row(3, "LMP101", "Neon"))])

    assert packed.evidence_text.endswith("[E1] S1 row 3: LMP101,Neon,\n")
