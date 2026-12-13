from genai_skopje.families.sheet import build_sheet
from genai_skopje.tables import audit
from genai_skopje.tables.audit import audit_facts
from genai_skopje.tables.base import Fact, Tables, TableLimits, TableMentions
from genai_skopje.tables.mentions import find_mentions
from tables.fixtures import build_fixture

LIMITS = TableLimits()
TEXT = "What happened on 2025-03-04 for idx 5?"


def run(text=TEXT):
    tables = build_fixture()
    return audit_facts(tables, find_mentions(text, tables, LIMITS), LIMITS)


def test_order_of_facts():
    facts = run().facts
    names = [f.name for f in facts]
    assert "2025-03-04" in names[0] and facts[0].topic == "grid"
    idx_row = next(i for i, n in enumerate(names) if n == "row 5 of table hourly (idx = 5)")
    date_rows = next(i for i, n in enumerate(names) if n == "sum of column alpha over the rows of table hourly dated 2025-03-04")
    assert 0 < idx_row < date_rows
    first = {}
    for i, f in enumerate(facts):
        first.setdefault(f.topic, i)
    assert first["mention"] < first["agreement"] < first["inventory"]
    assert first["agreement"] < first["identity"] if "identity" in first else True


def test_agreement_present_and_nothing_skipped():
    result = run()
    assert result.skipped == ()
    assert any(f.topic == "agreement" for f in result.facts)


def test_failing_function_is_skipped(monkeypatch):
    def boom(*args):
        raise ValueError("x")
    monkeypatch.setattr(audit, "agreement_facts", boom)
    result = run()
    assert result.skipped == ("agreement_facts",)
    assert not any(f.topic == "agreement" for f in result.facts)
    assert any(f.topic == "inventory" for f in result.facts)
    assert any(f.topic == "mention" for f in result.facts)


def test_no_mentions():
    result = run("nothing here")
    topics = {f.topic for f in result.facts}
    assert "mention" not in topics
    assert {"agreement", "inventory"} <= topics


def test_empty_tables():
    result = audit_facts(Tables({}), TableMentions((), (), (), ()), LIMITS)
    assert isinstance(result.facts, tuple)


def test_duplicates_dropped(monkeypatch):
    fact = Fact("grid", "same", 1)
    monkeypatch.setattr(audit, "AUDIT_ORDER", (("grid_facts", False), ("key_facts", False)))
    monkeypatch.setattr(audit, "grid_facts", lambda t, l: [fact, fact])
    monkeypatch.setattr(audit, "key_facts", lambda t, l: [Fact("grid", "same", 1, note="n"), Fact("grid", "same", 2)])
    assert [f.value for f in audit_facts(Tables({}), TableMentions((), (), (), ()), LIMITS).facts] == [1, 2]


def test_sheet_cut_keeps_mentions_and_agreement(capsys):
    facts = run().facts
    sheet = build_sheet(facts, 6000)
    full = sum(len(f.render(f"F{i}")) + 1 for i, f in enumerate(facts, 1))
    print("TOTAL", full, "KEPT", len(sheet.facts), "OF", len(facts))
    assert any(f.topic == "mention" for f in sheet.facts)
    assert any(f.topic == "agreement" for f in sheet.facts)


def test_the_audit_is_built_from_the_kinds_mapping():
    from genai_skopje.tables.kinds import AUDIT_KINDS, KIND_FUNCTIONS
    assert set(AUDIT_KINDS) == set(KIND_FUNCTIONS)
    assert [name for name, _ in audit.AUDIT_ORDER] == [n for kind in AUDIT_KINDS for n, _ in KIND_FUNCTIONS[kind]]
    assert audit.AUDIT_ORDER[0][0] == "mentioned_date_facts" and audit.AUDIT_ORDER[-1][0] == "inventory_facts"
