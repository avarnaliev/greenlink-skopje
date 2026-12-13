"""The follow-up requests of the model (package V2 plan, step 15, 16.11.2026): a sheet, or cells of a sheet; anything
else is a problem with a code, never with content."""

import pytest

from genai_skopje.packing.follow import parse_requests
from genai_skopje.packing.model import REQUEST_PROBLEMS, CellsRequest, RequestProblem, SheetRequest
from packingfixtures import COUNTING, settings


def test_sheet_and_cells_requests_are_read_with_their_ranges() -> None:
    data = {"requests": [{"kind": "sheet", "source": "S2", "sheet": "T01a"},
                         {"kind": "cells", "source": " s2 ", "sheet": "T01a", "cells": ["f17", "B30:C31", "C30"]}]}

    requests, problems = parse_requests(data, COUNTING)

    assert requests == (SheetRequest("S2", "T01a", 1),
                        CellsRequest("S2", "T01a", ("F17", "B30", "C30", "B31", "C31"), 2))
    assert problems == ()


def test_a_bare_list_is_read_too_and_a_reversed_range_in_order() -> None:
    requests, _ = parse_requests([{"kind": "cells", "source": "S1", "sheet": "Data", "cells": ["C31:B30"]}], COUNTING)

    assert requests == (CellsRequest("S1", "Data", ("B30", "C30", "B31", "C31"), 1),)


@pytest.mark.parametrize("item, reason", [
    ({"kind": "row", "source": "S1", "sheet": "Data", "row": 3}, "not_yet"),
    ({"kind": "key"}, "not_yet"),
    ({"kind": "rows_where"}, "not_yet"),
    ({"kind": "search", "text": "x"}, "not_yet"),
    ({"kind": "chart"}, "unknown_kind"),
    ({"kind": 3}, "malformed"),
    ("sheet S1", "malformed"),
    ({"kind": "sheet", "source": "S1"}, "malformed"),
    ({"kind": "sheet", "source": "", "sheet": "Data"}, "malformed"),
    ({"kind": "cells", "source": "S1", "sheet": "Data", "cells": "A1"}, "malformed"),
    ({"kind": "cells", "source": "S1", "sheet": "Data", "cells": []}, "malformed"),
    ({"kind": "cells", "source": "S1", "sheet": "Data", "cells": [5]}, "malformed"),
])
def test_other_requests_are_problems(item: object, reason: str) -> None:
    requests, problems = parse_requests({"requests": [item]}, COUNTING)

    assert requests == () and problems == (RequestProblem(1, reason),)
    assert reason in REQUEST_PROBLEMS


@pytest.mark.parametrize("data", [None, "requests", {"asks": []}, {"requests": "x"}, 5])
def test_an_answer_that_is_no_list_of_requests_is_malformed(data: object) -> None:
    assert parse_requests(data, COUNTING) == ((), (RequestProblem(0, "malformed"),))


def test_requests_over_their_limit_are_refused() -> None:
    item = {"kind": "sheet", "source": "S1", "sheet": "Data"}

    requests, problems = parse_requests([item, item, {"kind": "x"}, item, item], COUNTING)

    assert len(requests) == 2
    assert problems == (RequestProblem(3, "unknown_kind"), RequestProblem(4, "over_requests"),
                        RequestProblem(5, "over_requests"))


def test_cells_over_their_limit_keep_the_first_ones() -> None:
    item = {"kind": "cells", "source": "S1", "sheet": "Data", "cells": ["A1:A13"]}

    requests, problems = parse_requests([item], COUNTING)

    assert requests[0].cells == tuple(f"A{n}" for n in range(1, 13))
    assert problems == (RequestProblem(1, "over_cells"),)


def test_a_huge_range_is_never_unpacked_whole() -> None:
    item = {"kind": "cells", "source": "S1", "sheet": "Data", "cells": ["A1:ZZZ1000000"]}

    requests, problems = parse_requests([item], COUNTING)

    assert len(requests[0].cells) == 12 and problems == (RequestProblem(1, "over_cells"),)


def test_each_request_keeps_its_position_in_the_models_list() -> None:
    # The owner's decision of 16.11.2026: a problem names a request by its place in the model's own list.
    data = [{"kind": "nope"}, {"kind": "sheet", "source": "S9", "sheet": "Notes"}, "x",
            {"kind": "cells", "source": "S1", "sheet": "Data", "cells": ["A1"]}]

    requests, problems = parse_requests(data, settings(follow_up_max_requests=5))

    assert [request.position for request in requests] == [2, 4]
    assert problems == (RequestProblem(1, "unknown_kind"), RequestProblem(3, "malformed"))


@pytest.mark.parametrize("cells", [["A0"], ["AAAA1"], ["9A"], ["A1:"], ["A1:B0"]])
def test_a_bad_cell_is_a_problem_and_the_good_ones_stay(cells: list[str]) -> None:
    item = {"kind": "cells", "source": "S1", "sheet": "Data", "cells": ["B2"] + cells}

    requests, problems = parse_requests([item, dict(item, cells=cells)], COUNTING)

    assert requests == (CellsRequest("S1", "Data", ("B2",), 1),)
    assert problems == (RequestProblem(1, "bad_cell"), RequestProblem(2, "bad_cell"))
