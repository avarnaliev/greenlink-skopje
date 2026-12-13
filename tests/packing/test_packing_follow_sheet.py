"""follow_up() for a sheet (package V2 plan, step 16, 16.11.2026): the overview and projection of the sheet the model
asks for, with labels after those of the pack, in at most follow_up_max_rounds rounds."""

from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.locators import Line, SheetRow
from genai_skopje.packing import pack
from genai_skopje.packing.follow import follow_up, parse_requests
from genai_skopje.packing.model import CellsRequest, RequestProblem, SheetRequest
from genai_skopje.readers import Piece
from packingfixtures import COUNTING, data_folder, hit, question, result, settings, store, xlsx

BOOK = xlsx({"Notes": {1: ["Number", "Note"], 2: [1, "Draft figures."]},
             "Data|2032": {1: ["Area", "Visits 2032", "Costs"], 2: ["Total", 10, 12], 3: ["North", 4, 5]},
             "Same": {1: ["a"]}, "same": {1: ["b"]}, "Cover": {1: ["About these tables"]},
             "Blank": {1: ["Area", "Loans"], 2: [None, 5]}})
QUESTION = "What were the visits in 2032?"
DATA_TITLE, DATA_COLUMNS = "[S1 sheet Data 2032, 3 rows]\n", "columns of row 1: A=Area | B=Visits 2032\n"
DATA_ROW_2 = "[E3] row 2: A=Total | B=10\n"


@pytest.fixture
def packing(tmp_path: Path):
    data, sources = data_folder(tmp_path, {"SRC_w": ("book.xlsx", BOOK), "SRC_n": ("notes.txt", b"a note\n")})
    q = question(("SRC_w", "SRC_n"), text=QUESTION)
    opened = store(data)
    hits = [hit(sources["SRC_w"], Piece(SheetRow("Notes", 2), "A2: 1")), hit(sources["SRC_n"], Piece(Line(1), "x"))]

    def packed(limits=COUNTING):
        return q, pack(q, result(q, sources, hits, {"SRC_w": "xlsx", "SRC_n": "text"}), sources, store=opened,
                       settings=limits), opened

    yield packed
    opened.close()


@pytest.fixture
def setup(packing):
    return packing()


def test_a_requested_sheet_is_given_with_labels_after_those_of_the_pack(setup) -> None:
    q, packed, opened = setup
    # E1:A and E1:B: the hit row on Notes gives its cells (review round 4, 16.11.2026).
    assert sorted(packed.labels) == ["E1", "E1:A", "E1:B", "E2"]

    after = follow_up(q, packed, [SheetRequest("S1", "data|2032", 1)], store=opened, settings=COUNTING)

    assert after.added_text == ("[S1 sheet Data 2032, 3 rows]\ncolumns of row 1: A=Area | B=Visits 2032\n"
                                "[E3] row 2: A=Total | B=10\n[E4] row 3: A=North | B=4\n")
    assert after.labels["E3:B"].locator.cell == "B2" and after.labels["E4"].locator == SheetRow("Data 2032", 3)
    assert (after.rounds, after.problems, after.evidence_text) == (1, (), packed.evidence_text)
    assert after.follow_up_tokens == len(after.added_text)


def test_a_sheet_already_shown_costs_nothing(setup) -> None:
    q, packed, opened = setup
    once = follow_up(q, packed, [SheetRequest("S1", " DATA 2032 ", 1)], store=opened, settings=COUNTING)

    again = follow_up(q, once, [SheetRequest("S1", "Notes", 1), SheetRequest("S1", "Data 2032", 2)], store=opened,
                      settings=COUNTING)

    assert again.added_text == once.added_text and again.rounds == 2
    assert again.problems == (RequestProblem(1, "already_shown"), RequestProblem(2, "already_shown"))


@pytest.mark.parametrize("request_, reason", [(SheetRequest("S9", "Notes", 1), "unknown_source"),
                                              (SheetRequest("S2", "Notes", 1), "not_a_workbook"),
                                              (SheetRequest("S1", "same", 1), "unknown_sheet"),
                                              (CellsRequest("S1", "Missing", ("A1",), 1), "unknown_sheet")])
def test_a_request_that_names_no_sheet_of_a_workbook_is_a_problem(setup, request_, reason: str) -> None:
    q, packed, opened = setup

    after = follow_up(q, packed, [request_], store=opened, settings=COUNTING)

    assert (after.added_text, after.rounds, after.problems) == ("", 1, (RequestProblem(1, reason),))


def test_a_round_over_the_limit_changes_nothing_but_its_problems(setup) -> None:
    q, packed, opened = setup
    done = replace(packed, rounds=2)

    after = follow_up(q, done, [SheetRequest("S1", "Data 2032", 1), SheetRequest("S1", "Same", 2)], store=opened,
                      settings=COUNTING)

    assert after == replace(done, problems=(RequestProblem(1, "over_rounds"), RequestProblem(2, "over_rounds")))


def test_no_request_is_no_round(setup) -> None:
    q, packed, opened = setup

    assert follow_up(q, packed, [], store=opened, settings=COUNTING) is packed


def test_a_sheet_over_the_token_limit_is_refused(setup) -> None:
    q, packed, opened = setup

    after = follow_up(q, packed, [SheetRequest("S1", "Data 2032", 1)], store=opened,
                      settings=settings(follow_up_max_tokens=10))

    assert (after.added_text, after.problems) == ("", (RequestProblem(1, "over_tokens"),))


def test_a_sheet_whose_overview_got_no_row_into_the_pack_can_still_be_asked_for(packing) -> None:
    # Review round 1, 16.11.2026: a sheet counts as shown only when a row of it got in.
    q, packed, opened = packing()
    q, tiny, opened = packing(settings(evidence_max_tokens=len(packed.sources_text) + 5))
    assert tiny.evidence_text == ""

    after = follow_up(q, tiny, [SheetRequest("S1", "Notes", 1)], store=opened, settings=COUNTING)

    assert after.added_text.startswith("[S1 sheet Notes, 2 rows]\n") and after.problems == ()


def test_a_sheet_whose_title_fits_but_no_row_is_refused_and_not_shown(setup) -> None:
    q, packed, opened = setup
    # One token short of the title, the columns and the shorter row: no row fits.
    limits = settings(follow_up_max_tokens=len(DATA_TITLE + DATA_COLUMNS + "[E3] row 3: A=North | B=4\n") - 1)

    after = follow_up(q, packed, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=limits)
    again = follow_up(q, after, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=COUNTING)

    assert (after.added_text, after.problems) == ("", (RequestProblem(1, "over_tokens"),))
    assert again.added_text.startswith(DATA_TITLE) and again.problems == ()


def test_a_sheet_with_exactly_one_row_in_is_shown(setup) -> None:
    q, packed, opened = setup
    limits = settings(follow_up_max_tokens=len(DATA_TITLE + DATA_COLUMNS + DATA_ROW_2))

    after = follow_up(q, packed, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=limits)
    again = follow_up(q, after, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=COUNTING)

    assert (after.added_text, after.problems) == (DATA_TITLE + DATA_COLUMNS + DATA_ROW_2, ())
    assert again.problems == (RequestProblem(1, "already_shown"),)


def test_a_sheet_without_rows_to_show_is_shown_by_its_title(setup) -> None:
    q, packed, opened = setup

    after = follow_up(q, packed, [SheetRequest("S1", "Blank", 1)], store=opened, settings=COUNTING)

    assert (after.added_text, after.problems) == ("[S1 sheet Blank, 2 rows]\n", ())


def test_a_sheet_of_one_header_like_row_shows_it_as_data(setup) -> None:
    # A header with no data row in its block is data (the owner's decision of 16.11.2026).
    q, packed, opened = setup

    after = follow_up(q, packed, [SheetRequest("S1", "Cover", 1)], store=opened, settings=COUNTING)

    assert (after.added_text, after.problems) == ("[S1 sheet Cover, 1 rows]\n[E3] row 1: A=About these tables\n", ())


def test_the_follow_up_tokens_are_summed_over_the_rounds(setup) -> None:
    # Review round 1, 16.11.2026: the second round has only what the first left of follow_up_max_tokens.
    q, packed, opened = setup
    first = follow_up(q, packed, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=COUNTING)
    limits = settings(follow_up_max_tokens=first.follow_up_tokens)
    once = follow_up(q, packed, [SheetRequest("S1", "Data 2032", 1)], store=opened, settings=limits)

    twice = follow_up(q, once, [CellsRequest("S1", "Data 2032", ("C2",), 1)], store=opened, settings=limits)

    assert once.added_text == first.added_text
    assert (twice.added_text, twice.problems) == (once.added_text, (RequestProblem(1, "over_tokens"),))


def test_follow_up_reports_a_problem_by_the_position_parse_requests_gave(setup) -> None:
    # The owner's decision of 16.11.2026: positions agree between parse_requests and follow_up.
    q, packed, opened = setup
    requests, problems = parse_requests([{"kind": "nope"}, {"kind": "sheet", "source": "S9", "sheet": "Notes"},
                                         {"kind": "sheet", "source": "S1", "sheet": "Same"}], COUNTING)

    after = follow_up(q, packed, requests, store=opened, settings=COUNTING)

    assert problems == (RequestProblem(1, "unknown_kind"),)
    assert after.problems == (RequestProblem(2, "unknown_source"), RequestProblem(3, "unknown_sheet"))


def test_a_round_over_the_limit_names_each_request_by_its_position(setup) -> None:
    q, packed, opened = setup
    requests, _ = parse_requests(["x", {"kind": "sheet", "source": "S1", "sheet": "Notes"}], COUNTING)

    after = follow_up(q, replace(packed, rounds=2), requests, store=opened, settings=COUNTING)

    assert after.problems == (RequestProblem(2, "over_rounds"),)


def test_the_pack_of_another_question_is_refused(setup) -> None:
    q, packed, opened = setup

    with pytest.raises(ValueError):
        follow_up(replace(q, id="q2"), packed, [SheetRequest("S1", "Notes", 1)], store=opened, settings=COUNTING)
