"""Reserve kinds (2.12.2026, experiment): with family_program_sure_only true a kind the provider lists in the optional
`reserve_kinds(part)` (a sure kind it adds to every part only as a reserve) does not make a part sure and is never the
source of a program fact. A part with no other sure kind goes the model way (counter "no_sure_kind"); a part whose other
sure kinds give no fact goes the model way too. False is as before."""

import pytest

from answering.answerfixtures import chat
from genai_skopje.gtfs.facts import RowRef
from model.fakeserver import fake  # noqa: F401 - a fixture of setup
from test_family_parts import fact, kinds_reply, setup  # noqa: F401
from test_family_program import PROGRAM, SELECT
from test_family_program_refuse import MODEL_TEXT, MODEL_WAY, TEXT
from test_family_sure import PART1, PART2, SureProvider, SureRecognized


class ReserveRecognized(SureRecognized):
    reserve: dict[str, list[str]] = {}

    def reserve_kinds(self, part):
        return list(self.reserve.get(part, []))


class ReserveProvider(SureProvider):
    def __init__(self, sure, reserve, facts=None) -> None:
        super().__init__(sure, facts)
        self.reserve = reserve

    def recognize(self, question, sources, data_dir, guides, settings, cache_dir=None):
        found = ReserveRecognized(sources, self.facts, self.asked)
        found.sure, found.reserve = self.sure, self.reserve
        self.recognized.append(found)
        return found


ONLY_RESERVE = ReserveProvider({PART1: ["count"], PART2: ["times"]}, {PART2: ["times"]})


@pytest.mark.parametrize("mode", [PROGRAM, SELECT])
def test_a_part_with_only_a_reserve_kind_goes_the_model_way_and_is_counted(setup, mode) -> None:
    answer, line, _ = setup(ONLY_RESERVE, *MODEL_WAY, **mode, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    counters = line["counters"]
    assert counters["family_answer_mode"] == ["model_fallback"]
    assert counters["family_program_refused"] == ["no_sure_kind"]
    assert counters["family_calls"] == 3


def test_a_reserve_kind_is_not_the_source_of_a_fact_after_the_data_kind_gave_none(setup) -> None:
    facts = {"times": [fact("first departure", "06:10", RowRef("notes", 3))],
             "count": [fact("trips on the date", 12, RowRef("notes", 1))]}
    provider = ReserveProvider({PART1: ["count"], PART2: ["route", "times"]}, {PART2: ["times"]}, facts)
    answer, line, _ = setup(provider, *MODEL_WAY, **PROGRAM, family_program_sure_only=True)
    assert answer.text == MODEL_TEXT
    assert line["counters"]["family_answer_mode"] == ["model_fallback"]
    # The part has a sure kind (route), so nothing is counted as refused.
    assert "family_program_refused" not in line["counters"]


def test_the_facts_of_the_data_kind_are_written_and_the_reserve_kind_is_left_out(setup) -> None:
    provider = ReserveProvider({PART1: ["count"], PART2: ["times", "route"]}, {PART2: ["times"]})
    answer, line, _ = setup(provider, **PROGRAM, family_program_sure_only=True)
    assert answer.text == "trips on the date is 12. route of the trip is R7."
    assert line["counters"]["family_kinds"] == ["p1_count", "p2_route"]


def test_select_does_not_let_the_model_lead_with_a_reserve_kind(setup) -> None:
    provider = ReserveProvider({PART1: ["count"], PART2: ["times", "route"]}, {PART2: ["times"]})
    answer, line, _ = setup(provider, chat(kinds_reply((1, ["count"]), (2, ["times"]))), **SELECT,
                            family_select_model_first=True, family_program_sure_only=True)
    assert answer.text == "trips on the date is 12. route of the trip is R7."
    assert line["counters"]["family_answer_mode"] == ["select"]


# Guard tests (they pass from the start): with the setting off nothing changes.
def test_guard_off_a_reserve_kind_counts_as_sure(setup) -> None:
    answer, line, _ = setup(ONLY_RESERVE, **PROGRAM)
    assert answer.text == TEXT
    assert line["counters"]["family_answer_mode"] == ["program"] and "family_program_refused" not in line["counters"]


def test_guard_a_provider_without_reserve_kinds_is_unchanged_with_the_setting_on(setup) -> None:
    answer, line, _ = setup(SureProvider({PART1: ["count"], PART2: ["times"]}), **PROGRAM,
                            family_program_sure_only=True)
    assert answer.text == TEXT
    assert line["counters"]["family_answer_mode"] == ["program"]
