"""The menu of the kinds of facts and the small sheet of the chosen kinds (F02, experiment). Synthetic tables only.
No test asserts the wording of a fact of another module: topics, counts and order only."""

from genai_skopje.gtfs.facts import RowRef
from genai_skopje.tables import kinds
from genai_skopje.tables.base import Fact, TableLimits
from genai_skopje.tables.kinds import KIND_MENU, KindLimits, kind_facts, menu_text
from genai_skopje.tables.mentions import find_mentions
from tables.fixtures import build_fixture

LIMITS = TableLimits()
TEXT = "What happened on 2025-03-04 in the tables?"


def build(ids, text=TEXT, kind_limits=KindLimits(), analysis=()):
    tables = build_fixture()
    return kind_facts(ids, tables, find_mentions(text, tables, LIMITS), LIMITS, kind_limits, analysis)


def test_the_menu_has_eight_kinds_with_a_line_each():
    assert [k.id for k in KIND_MENU] == ["inventory", "grid", "mentioned", "agreement", "identity", "extremes",
                                         "analysis", "expression"]
    assert all(k.description.strip() and "\n" not in k.description for k in KIND_MENU)


def test_menu_text_has_a_line_per_kind():
    lines = menu_text().split("\n")
    assert len(lines) == 8 and lines[0].startswith("inventory: ") and lines[7].startswith("expression: ")
    assert menu_text(KIND_MENU[:1]) == f"inventory: {KIND_MENU[0].description}"


def test_one_kind_gives_only_its_topic():
    facts = build(["grid"])
    assert facts and {f.topic for f in facts} == {"grid"}


def test_two_kinds_share_the_slots_round_robin():
    full = build(["mentioned"], kind_limits=KindLimits(max_facts_per_part=100))
    assert len(full) > 6  # one kind alone would fill the sheet
    facts = build(["mentioned", "agreement"])
    assert len(facts) == 12
    only_agreement = build(["agreement"], kind_limits=KindLimits(max_facts_per_part=100))
    assert facts[0::2] == full[:6] and facts[1::2] == only_agreement[:6]  # alternating, each in its own order


def test_menu_order_not_request_order():
    a = build(["agreement", "grid"])
    assert [f.topic for f in a[:2]] == ["grid", "agreement"]


def test_more_than_three_ids_keep_the_first_three():
    facts = build(["grid", "agreement", "identity", "extremes"], kind_limits=KindLimits(max_facts_per_part=100))
    assert "extremes" not in {f.topic for f in facts} and {"grid", "agreement"} <= {f.topic for f in facts}


def test_unknown_and_repeated_ids_are_ignored_and_do_not_use_a_place():
    assert build(["nothing"]) == []
    assert build([]) == []
    facts = build(["bogus", "grid", "grid", "agreement"], kind_limits=KindLimits(max_kinds_per_part=2))
    assert {f.topic for f in facts} == {"grid", "agreement"}


def test_a_raising_function_is_skipped(monkeypatch):
    def boom(*args):
        raise ValueError("x")
    monkeypatch.setattr(kinds, "agreement_facts", boom)
    facts = build(["agreement", "grid"])
    assert facts and {f.topic for f in facts} == {"grid"}


def test_analysis_and_expression_come_from_the_given_facts():
    aggregate = Fact("analysis", "[r1] sum", 5, "", (RowRef("daily"),))
    expression = Fact("analysis", "[r2] r1 * 2", 10)
    both = build(["analysis", "expression"], analysis=[aggregate, expression])
    assert both == [aggregate, expression]
    assert build(["analysis"], analysis=[aggregate, expression]) == [aggregate]
    assert build(["expression"], analysis=[aggregate, expression]) == [expression]
    assert build(["analysis"]) == []


# ---- most important first inside a kind (30.11.2026)

def of_kind(kind_id, text=TEXT):
    tables = build_fixture()
    return kinds.facts_of_kind(kind_id, tables, find_mentions(text, tables, LIMITS), LIMITS)


def test_agreement_puts_differing_dates_first_then_one_sided_dates_and_the_totals_last():
    facts = of_kind("agreement")
    ranks = [kinds._agreement_rank(f) for f in facts]
    assert ranks == sorted(ranks)
    assert facts[0].name.startswith("dates where the daily sum of ") and facts[0].value > 0
    assert facts[-1].name.startswith("total of")
    # alpha, gamma and idx differ (idx on all 10 dates); beta agrees, so it comes after the three that differ
    differing = [f.name for f in facts if " differs between " in f.name and f.value > 0]
    assert len(differing) == 3 and facts.index(next(f for f in facts if f.value == 0)) >= 3


def test_identity_puts_the_violated_identity_first():
    facts = of_kind("identity")
    assert [f.value for f in facts] == [1, 0]
    assert "table hourly" in facts[0].name


def test_mentioned_puts_rows_and_sums_of_the_date_before_its_grid_labels():
    facts = of_kind("mentioned")
    topics = [f.topic for f in facts]
    assert topics == sorted(topics, key=lambda t: t != "mention") and topics[0] == "mention"
    assert "grid" in topics


def test_grid_puts_incomplete_dates_and_missing_cells_before_the_general_numbers():
    facts = of_kind("grid")
    names = [f.name for f in facts]
    first_general = next(i for i, n in enumerate(names) if n.startswith("number of distinct dates"))
    for name in ("dates of table hourly with fewer rows than the usual 24", "missing (date, slot) cells in table hourly"):
        assert names.index(name) < first_general
    # what has nothing wrong (a count of 0) comes after what has, but before the general numbers
    assert names.index("calendar dates without a row in table hourly between its first and last date") > names.index(
        "missing (date, slot) cells in table hourly")


def test_inventory_puts_row_counts_then_keys_then_column_profiles_and_the_rows_last():
    names = [f.name for f in of_kind("inventory")]
    ranks = [kinds._inventory_rank(f) for f in of_kind("inventory")]
    assert ranks == sorted(ranks)
    assert names[0] == "number of data rows in table hourly" and names[1] == "number of data rows in table daily"
    assert names[-1].startswith("row ") and "(last row)" in names[-1]


def test_extremes_and_unknown_kinds_keep_their_order():
    tables = build_fixture()
    assert [f.name for f in of_kind("extremes")][:2] == ["smallest alpha in table daily",
                                                          "the row of table daily with the smallest alpha "
                                                          "(row 1, date 2025-03-01)"]
    assert kinds.facts_of_kind("nope", tables, find_mentions(TEXT, tables, LIMITS), LIMITS) == []


def test_the_same_fact_is_given_once():
    facts = of_kind("mentioned")
    keys = [(f.topic, f.name, repr(f.value)) for f in facts]
    assert len(keys) == len(set(keys))
