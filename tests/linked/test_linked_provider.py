"""The linked-tables provider (F03, 30.11.2026): recognition and each reason for not recognising, the always-given
facts, where a fact comes from, the notes and the flag. Synthetic tables and codebook with invented generic names; the
optional call is a stub, so these tests do not need the model or the request code."""

import sys
import types
from dataclasses import dataclass, replace
from datetime import date, time
from pathlib import Path

import pytest
from answering.answerfixtures import question as make_question, run_settings
from codebookfixtures import workbook
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.families.provider import Menu, NotRecognized
from genai_skopje.families.registry import providers
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked import load as load_module
from genai_skopje.linked.choose import ChooseSettings, choose_labels, first_labels
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange
from genai_skopje.linked.dates import Window
from genai_skopje.linked.params import TYPES, PartParams
from genai_skopje.linked import provider as provider_module
from genai_skopje.linked.provider import NOTES, LinkedProvider, ask_settings
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.tables import _records
from genai_skopje.locators import Header, Row, SheetRow, format_locator
from packing.packingfixtures import data_folder
from model.fakeserver import fake  # noqa: F401 - a fixture
from tablefixtures import EVENT_CSV, MEMBER_CSV, UNIT_CSV

CODEBOOK = workbook({"Codes": {
    1: ["Table", "Variable", "Code", "Meaning"],
    2: ["event", "kind", 1, "Alpha"],
    3: ["event", "kind", 2, "Beta"],
    4: ["event", "kind", 3, "Gamma"],
    5: ["event", "kind", 9, "Unknown"],
    6: ["member", "grp", 1, "Left"],
    7: ["member", "grp", 2, "Right"],
    8: ["member", "grp", 9, "Unknown"],
}})
BOOK = ("survey_codes.xlsx", CODEBOOK)
EVENT = ("event.csv", EVENT_CSV.encode())
UNIT = ("unit.csv", UNIT_CSV.encode())
MEMBER = ("member.csv", MEMBER_CSV.encode())
ALL = {"B1": BOOK, "T1": EVENT, "T2": UNIT, "T3": MEMBER}


@pytest.fixture(autouse=True)
def fresh_cache():
    load_module._cache.clear()
    provider_module._documents_cache.clear()
    yield
    load_module._cache.clear()
    provider_module._documents_cache.clear()


def settings(**changes: object):
    return run_settings(**({"family_linked": True, "linked_ask": False} | changes))


def recognize(tmp_path: Path, files: dict, text: str = "How many events of type Beta are there?", **changes: object):
    data, sources = data_folder(tmp_path, files)
    question = make_question(tuple(files), text)
    return LinkedProvider().recognize(question, sources, data, [], settings(**changes)), sources


def code_of(tmp_path: Path, files: dict, **changes: object) -> str:
    with pytest.raises(NotRecognized) as error:
        recognize(tmp_path, files, **changes)
    return error.value.code


# Recognition.

def test_a_codebook_with_linked_tables_is_recognized_and_the_notes_say_what_the_facts_mean(tmp_path: Path) -> None:
    found, _ = recognize(tmp_path, ALL)
    assert found is not None and found.notes == NOTES
    assert set(found.loaded.tables.tables) == {"event", "unit", "member"}
    assert found.loaded.codebook.source == "survey_codes"
    # The codebook reaches the columns of the tables it names.
    assert found.loaded.tables.code_map("event", "kind")["2"] == "Beta"
    assert found.loaded.tables.missing_codes("member", "grp") == frozenset({"9"})


def test_the_notes_name_the_unit_the_two_ways_the_codes_and_the_two_denominators() -> None:
    lowered = NOTES.lower()
    assert "distinct keys" in lowered and "ways to link" in lowered and "label" in lowered
    assert "no data" in lowered and "two denominators" in lowered


def test_without_a_codebook_no_table_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("a table was read")

    monkeypatch.setattr(load_module, "_table", never)
    assert code_of(tmp_path, {"T1": EVENT, "T2": UNIT, "T3": MEMBER}) == "no_codebook"


def test_a_codebook_with_too_few_entries_is_no_codebook(tmp_path: Path) -> None:
    assert code_of(tmp_path, ALL, linked_min_codebook_entries=8) == "no_codebook"
    recognized, _ = recognize(tmp_path / "again", ALL, linked_min_codebook_entries=7)
    assert recognized is not None


def test_one_table_with_a_column_of_the_codebook_is_enough_and_links_are_no_condition(tmp_path: Path) -> None:
    one, _ = recognize(tmp_path, {"B1": BOOK, "T1": EVENT})
    assert one is not None and set(one.loaded.tables.tables) == {"event"} and one.loaded.changes == {}
    other = ("other.csv", b"city,size\nA,1\nB,2\n")
    unlinked, _ = recognize(tmp_path / "unlinked", {"B1": BOOK, "T1": EVENT, "T2": other})
    assert unlinked is not None and set(unlinked.loaded.tables.tables) == {"event", "other"}


def test_tables_with_no_column_of_the_codebook_and_no_change_table_are_not_linked_tables(tmp_path: Path) -> None:
    other = ("other.csv", b"city,size\nA,1\nB,2\n")
    assert code_of(tmp_path, {"B1": BOOK, "T1": other}) == "no_linked_tables"
    assert code_of(tmp_path / "none", {"B1": BOOK}) == "no_linked_tables"


def test_a_table_that_cannot_be_read_is_linked_unreadable(tmp_path: Path) -> None:
    damaged = ("unit.csv", b"ev_key,sub_no\n1,\x001\n")
    assert code_of(tmp_path, {"B1": BOOK, "T1": EVENT, "T2": damaged}) == "linked_unreadable"


def test_a_table_file_over_the_size_limit_is_too_large(tmp_path: Path) -> None:
    assert code_of(tmp_path, ALL, linked_max_file_bytes=len(MEMBER_CSV) - 1) == "linked_too_large"
    recognized, _ = recognize(tmp_path / "exact", ALL, linked_max_file_bytes=len(MEMBER_CSV))
    assert recognized is not None


def test_rows_over_the_limit_in_all_the_tables_are_too_large(tmp_path: Path) -> None:
    assert code_of(tmp_path, ALL, linked_max_rows=49) == "linked_too_large"  # 10 + 15 + 25 rows are 50
    recognized, _ = recognize(tmp_path / "exact", ALL, linked_max_rows=50)
    assert recognized is not None


def test_a_guide_of_the_question_is_never_a_table(tmp_path: Path) -> None:
    data, sources = data_folder(tmp_path, ALL)
    question = make_question(tuple(ALL))

    class Guide:
        def __init__(self, source_id: str) -> None:
            self.source_id = source_id

    found = LinkedProvider().recognize(question, sources, data, [Guide("T2"), Guide("T3")], settings())
    assert set(found.loaded.tables.tables) == {"event"}  # only the event table is left


def test_a_csv_codebook_is_read_and_its_file_is_not_a_table(tmp_path: Path) -> None:
    text = "table,field,code,label\nevent,kind,1,Alpha\nevent,kind,2,Beta\nevent,kind,9,Unknown\n"
    found, _ = recognize(tmp_path, {"B1": ("codes.csv", text.encode()), "T1": EVENT, "T2": UNIT})
    assert found is not None and set(found.loaded.tables.tables) == {"event", "unit"}


def test_the_result_is_kept_for_the_next_question_with_the_same_sources(tmp_path: Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    first, _ = recognize(tmp_path, ALL)
    monkeypatch.setattr(load_module, "read_linked", lambda *a, **k: pytest.fail("read again"))
    second, _ = recognize(tmp_path, ALL, text="Another question about the units.")
    assert second is not None and second.loaded is first.loaded


# The flag.

def test_the_family_is_off_by_default_and_the_provider_follows_the_gtfs_one() -> None:
    default = run_settings().answering
    assert not default.family_linked and not LinkedProvider().enabled(default)
    assert LinkedProvider().enabled(replace(default, family_linked=True))
    # The more specific families first and tables, the most general, last: linked comes after gtfs, before tables.
    names = [provider.name for provider in providers()]
    assert names[0] == "gtfs" and names.count("linked") == 1 and names.index("linked") < names.index("tables")


# The facts.

def test_the_facts_hold_rows_ways_the_matched_terms_and_their_codebook_entries(tmp_path: Path) -> None:
    found, _ = recognize(tmp_path, ALL)
    facts = found.facts(ask=None)  # linked_ask is off: the call is never made
    rows = {fact.name: fact.value for fact in facts if fact.topic == "count"}
    assert rows == {"number of rows of table event": 10, "number of rows of table member": 25,
                    "number of rows of table unit": 15}
    assert any(fact.topic == "link" and "'event' and table 'unit'" in fact.name for fact in facts)
    terms = [fact for fact in facts if fact.topic == "term"]
    assert [(fact.value, "field kind" in fact.name) for fact in terms] == [("2", True)]
    book = [fact for fact in facts if fact.topic == "codebook"]
    assert book[0].name == "number of codes of field kind of table event" and book[0].value == 4
    assert any("label of code 2 of field kind" in fact.name and fact.value == "Beta" for fact in book)
    assert not any("grp" in fact.name for fact in book)  # nothing in the question mentions the other field


def test_a_question_that_matches_no_label_still_gets_rows_and_ways(tmp_path: Path) -> None:
    found, _ = recognize(tmp_path, ALL, text="Describe the data.")
    topics = {fact.topic for fact in found.facts(ask=None)}
    assert topics == {"count", "link"}


def test_a_term_for_a_column_the_table_does_not_have_is_left_out(tmp_path: Path) -> None:
    text = b"Table,Variable,Code,Meaning\nevent,nothing,1,Zeta\nevent,nothing,2,Eta\nevent,nothing,3,Theta\nevent,kind,1,Alpha\n"
    found, _ = recognize(tmp_path, {"B1": ("codes.csv", text), "T1": EVENT, "T2": UNIT},
                         text="Is Zeta here?")
    assert [fact.topic for fact in found.facts(ask=None) if fact.topic in ("term", "codebook")] == []


def test_the_codebook_fields_listed_are_limited_by_the_settings(tmp_path: Path) -> None:
    text = "How many Beta and Left members are there?"
    both, _ = recognize(tmp_path, ALL, text=text, linked_codebook_fields=2)
    assert {"kind", "grp"} <= {name.split()[5] for name in
                               (fact.name for fact in both.facts(ask=None) if fact.name.startswith("number of codes"))}
    load_module._cache.clear()
    one, _ = recognize(tmp_path / "one", ALL, text=text, linked_codebook_fields=1)
    assert len([fact for fact in one.facts(ask=None) if fact.name.startswith("number of codes")]) == 1


# The optional call.

class _Stub:
    def __init__(self, result) -> None:
        self.result, self.calls = result, []

    def __call__(self, ask, loaded, question, guide, matches, convention, cfg):
        self.calls.append((question, guide, [match.code for match in matches], convention))
        return self.result


def test_the_call_adds_its_facts_last_and_gets_the_question_the_guide_and_the_matches(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    extra = Fact("count", "asked", 3, "count")
    stub = _Stub([extra])
    monkeypatch.setattr(provider_module, "_call_ask", stub)
    found, _ = recognize(tmp_path, ALL, linked_ask=True)
    facts = found.facts(ask=object())
    assert facts[-1] is extra and len(stub.calls) == 1
    question, guide, codes, convention = stub.calls[0]
    assert "Beta" in question and guide == "(none)" and codes == ["2"] and convention is None


def test_a_call_with_no_reply_adds_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found, _ = recognize(tmp_path, ALL, linked_ask=False)
    without = found.facts(ask=None)
    monkeypatch.setattr(provider_module, "_call_ask", _Stub(None))
    load_module._cache.clear()
    asked, _ = recognize(tmp_path / "asked", ALL, linked_ask=True)
    assert asked.facts(ask=object()) == without


def test_with_linked_ask_off_the_call_is_never_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub = _Stub([Fact("count", "asked", 3)])
    monkeypatch.setattr(provider_module, "_call_ask", stub)
    found, _ = recognize(tmp_path, ALL, linked_ask=False)
    found.facts(ask=object())
    assert stub.calls == []


def test_the_settings_of_the_call_come_from_the_linked_settings() -> None:
    @dataclass(frozen=True)
    class Mine:
        max_tokens: int = 1
        attempts: int = 1
        max_requests: int = 1
        other: int = 7

    cfg = replace(run_settings().answering, linked_ask_max_tokens=300, linked_ask_attempts=1, linked_max_requests=2)
    assert ask_settings(cfg, Mine) == Mine(max_tokens=300, attempts=1, max_requests=2, other=7)


# Where a fact comes from.

def test_a_row_of_a_table_and_its_header_are_located_in_its_source(tmp_path: Path) -> None:
    found, sources = recognize(tmp_path, ALL)
    assert found.locate(RowRef("member", 3, "age")) == (sources["T3"], format_locator(Row(3)))
    assert found.locate(RowRef("event")) == (sources["T1"], format_locator(Header()))
    assert found.locate(RowRef("nothing", 1)) is None


def test_a_row_of_the_codebook_is_located_as_the_row_of_its_sheet(tmp_path: Path) -> None:
    found, sources = recognize(tmp_path, ALL)
    assert found.locate(RowRef("survey_codes:Codes", 3, "")) == (sources["B1"], format_locator(SheetRow("Codes", 3)))
    assert found.locate(RowRef("survey_codes")) == (sources["B1"], format_locator(Header()))
    assert found.locate(RowRef("other_codes:Codes", 3, "")) is None


def test_the_refs_of_the_term_and_codebook_facts_can_all_be_located(tmp_path: Path) -> None:
    found, _ = recognize(tmp_path, ALL)
    refs = [ref for fact in found.facts(ask=None) for ref in fact.refs]
    assert refs and all(found.locate(ref) is not None for ref in refs)


def test_a_csv_codebook_row_is_located_by_the_row_of_the_table_reader(tmp_path: Path) -> None:
    text = "table,field,code,label\nevent,kind,1,Alpha\nevent,kind,2,Beta\nevent,kind,9,Unknown\n"
    found, sources = recognize(tmp_path, {"B1": ("codes.csv", text.encode()), "T1": EVENT, "T2": UNIT})
    assert found.locate(RowRef("codes", 2, "")) == (sources["B1"], format_locator(Row(2)))  # data row 2
    assert found.locate(RowRef("codes", 0, "")) == (sources["B1"], format_locator(Header()))


def test_a_csv_codebook_with_a_blank_line_and_an_empty_record_is_located_at_the_text_of_its_row(tmp_path: Path) -> None:
    text = "table,field,code,label\n\nevent,kind,1,Alpha\n,,,\nevent,kind,2,Beta\nevent,kind,9,Unknown\n"
    found, sources = recognize(tmp_path, {"B1": ("codes.csv", text.encode()), "T1": EVENT, "T2": UNIT})
    entry = next(e for e in found.loaded.codebook.entries if e.code == "2")
    source, locator = found.locate(found.loaded.codebook.ref(entry))
    assert source is sources["B1"] and locator == format_locator(Row(2))
    readers = found.settings.readers
    records = dict(_records(source_input(tmp_path / "data", source, readers, None), readers))
    assert records[2][3] == "Beta"


def test_headers_that_differ_only_by_case_keep_their_own_values(tmp_path: Path) -> None:
    event = ("event.csv", b"ev_key,Kind,KIND,flag_a\n1,a1,b1,1\n2,a2,b2,0\n3,a3,b3,1\n4,a4,b4,0\n5,a5,b5,1\n6,a6,b6,0\n7,a7,b7,1\n8,a8,b8,0\n9,a9,b9,1\n10,a10,b10,0\n")
    found, _ = recognize(tmp_path, {"B1": BOOK, "T1": event, "T2": UNIT})
    table = found.loaded.tables.table("event")
    assert list(table.column("kind")) == [f"a{i}" for i in range(1, 11)]
    assert list(table.column("kind_2")) == [f"b{i}" for i in range(1, 11)]
    assert list(table.column("flag_a")) == [str(i % 2) for i in range(1, 11)]


def test_a_big_workbook_is_not_tried_as_a_codebook(tmp_path: Path) -> None:
    assert code_of(tmp_path, ALL, linked_codebook_max_bytes=len(CODEBOOK) - 1) == "no_codebook"
    recognized, _ = recognize(tmp_path / "exact", ALL, linked_codebook_max_bytes=len(CODEBOOK))
    assert recognized is not None


def test_without_a_csv_file_no_workbook_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args, **kwargs):
        raise AssertionError("a codebook was read")

    monkeypatch.setattr(load_module, "read_codebook", never)
    assert code_of(tmp_path, {"B1": BOOK}) == "no_linked_tables"
    assert code_of(tmp_path / "text", {"B1": BOOK, "G1": ("guide.txt", b"text"), "G2": ("page.html", b"<p>x</p>")}
                   ) == "no_linked_tables"


def test_a_csv_codebook_is_tried_only_with_at_least_two_csv_files(tmp_path: Path) -> None:
    text = ("table,field,code,label\nevent,kind,1,Alpha\nevent,kind,2,Beta\nevent,kind,9,Unknown\n").encode()
    assert code_of(tmp_path, {"B1": ("codes.csv", text)}) == "no_codebook"  # one CSV file: no table beside it
    recognized, _ = recognize(tmp_path / "two", {"B1": ("codes.csv", text), "T1": EVENT})
    assert recognized is not None and set(recognized.loaded.tables.tables) == {"event"}


def test_documents_of_the_question_are_never_tables(tmp_path: Path) -> None:
    files = ALL | {"G1": ("guide.txt", b"Dates are dd/mm/yyyy.\nA,B,C\n1,2,3\n"), "G2": ("page.html", b"<table></table>")}
    found, _ = recognize(tmp_path, files)
    assert set(found.loaded.tables.tables) == {"event", "unit", "member"}


def test_a_table_of_changes_alone_beside_the_codebook_is_a_whole_case_with_no_shared_key(tmp_path: Path) -> None:
    found, _ = recognize(tmp_path, {"B1": BOOK, "T1": CHANGE})
    assert found is not None and set(found.loaded.changes) == {"chg"}
    assert found.loaded.changes["chg"].keys == ("rec_id",) and found.loaded.tables.codes == {}
    other = ("other.csv", b"city,size\nA,1\nB,2\n")
    both, _ = recognize(tmp_path / "both", {"B1": BOOK, "T1": CHANGE, "T2": other})
    assert both is not None and set(both.loaded.changes) == {"chg"}  # no key shared with the other table is looked for


def test_a_table_with_a_key_and_a_variable_but_no_old_or_new_value_is_no_table_of_changes(tmp_path: Path) -> None:
    plain = ("log.csv", b"rec_id,field_name,note\n1,a,x\n2,b,y\n")
    assert code_of(tmp_path, {"B1": BOOK, "T1": plain}) == "no_linked_tables"


# The menu (skeleton v2): the kinds, and the facts of one kind for one part of the question. The program builds the
# conditions of a part (linked.extract) and computes the facts (linked.battery); the model only chooses between labels.

BETA = LabelPick("event", "kind", ("2",), "Beta")
ALPHA = LabelPick("event", "kind", ("1",), "Alpha")
GAMMA = LabelPick("event", "kind", ("3",), "Gamma")
VISIT = ("visit.csv", b"id,stamp\n1,2021-03-01 07:30:00\n2,2021-03-01 08:15:00\n3,2021-03-02 07:45:00\n"
                      b"4,2021-03-06 07:50:00\n5,2021-03-01 10:00:00\n")
CHANGE = ("chg.csv", b"rec_id,year,field_name,old_value,new_value,changed_on\n"
                     b"101,2020,status,open,closed,2021-01-05\n101,2021,owner,ann,bob,2021-02-10\n"
                     b"102,2020,status,closed,open,2021-03-01\n102,2021,status,open,closed,2021-04-01\n")


class _Ask:
    """The family's call: gives the replies in order and records what it was asked."""

    def __init__(self, *replies) -> None:
        self.prompts, self.replies, self.calls = load_prompts(), list(replies), []

    def __call__(self, system, prompt, schema, max_tokens):
        self.calls.append((prompt, schema, max_tokens))
        return self.replies.pop(0) if self.replies else None


def stub(monkeypatch: pytest.MonkeyPatch, name: str, **attrs: object) -> None:
    """A module of the family that is read lazily, replaced for one test."""
    module = types.ModuleType(f"genai_skopje.linked.{name}")
    for key, value in attrs.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, module.__name__, module)


class _Pipeline:
    """Stubs of the extraction and the battery that record what they got."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cond: Conditions, facts: list[Fact]) -> None:
        self.cond, self.facts, self.extracted, self.computed = cond, facts, [], []
        stub(monkeypatch, "extract", extract_conditions=self.extract)
        stub(monkeypatch, "battery", battery_facts=self.battery)

    def extract(self, part, context, guide, codebook, ts, convention):
        self.extracted.append((part, context, guide, convention))
        return self.cond

    def battery(self, ts, cond, kind, guide, settings=None, *, part="", convention=None):
        self.computed.append((kind, cond, guide))
        return list(self.facts)


def the_menu(tmp_path: Path, text: str = "Left and Beta", files: dict | None = None, **changes: object):
    found, _ = recognize(tmp_path, files or ALL, text=text, **({"linked_ask": True} | changes))
    return found


def test_the_recognized_tables_are_a_menu_with_the_planned_kinds(tmp_path: Path) -> None:
    found = the_menu(tmp_path)

    assert isinstance(found, Menu)
    assert [kind.id for kind in found.kinds()] == ["count_share", "two_ways", "sum", "lookup", "date_time",
                                                   "weekday_check", "changes", "threshold", "absent", "overview"]


def test_a_count_kind_gets_the_conditions_of_its_part_and_the_context_and_gives_the_facts_of_the_battery(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, sources = data_folder(tmp_path, ALL)
    question = make_question(tuple(ALL), "How many Left members? And how many Beta events?",
                             context="Dates are dd/mm/yyyy.")
    found = LinkedProvider().recognize(question, sources, data, [], settings(linked_ask=True))
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    ask = _Ask()

    facts = found.facts_for("count_share", "And how many Beta events?", ask, 12)

    assert [(fact.value, fact.sentence) for fact in facts] == [(4, "n: 4 count.")]
    part, context, guide, convention = pipeline.extracted[0]
    assert part == "And how many Beta events?" and context == "Dates are dd/mm/yyyy."
    assert convention is None and pipeline.computed[0][0] == "count_share" and pipeline.computed[0][1].labels == (BETA,)
    assert ask.calls == []  # nothing ambiguous: no call


@pytest.mark.parametrize("kind", ["count_share", "two_ways", "sum", "threshold"])
def test_every_battery_kind_goes_through_the_battery_with_its_own_name(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])

    the_menu(tmp_path).facts_for(kind, "Beta events?", _Ask(), 12)

    assert pipeline.computed[0][0] == kind


def test_the_facts_of_a_kind_are_cut_to_the_limit_and_a_limit_below_one_or_an_unknown_kind_gives_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", f"n{i}", i, "count") for i in range(5)])
    found = the_menu(tmp_path)

    assert [fact.value for fact in found.facts_for("count_share", "Beta?", _Ask(), 2)] == [0, 1]
    assert found.facts_for("count_share", "Beta?", _Ask(), 0) == []
    assert found.facts_for("nothing", "Beta?", _Ask(), 12) == []


def test_the_labels_the_program_could_not_decide_between_are_chosen_by_one_closed_call_once_for_the_part(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(labels=(BETA,), ambiguous=((ALPHA, GAMMA),))
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 4, "count")])
    found, ask = the_menu(tmp_path), _Ask({"choice": "B"})

    found.facts_for("count_share", "Which events?", ask, 12)
    found.facts_for("sum", "Which events?", ask, 12)  # a second kind of the same part: no second extraction or call

    assert len(ask.calls) == 1 and len(pipeline.extracted) == 1
    prompt, schema, _ = ask.calls[0]
    assert "A: Alpha" in prompt and "B: Gamma" in prompt and "Which events?" in prompt
    assert schema["properties"]["choice"]["enum"] == ["A", "B"] and schema["additionalProperties"] is False
    assert [item[1].labels for item in pipeline.computed] == [(BETA, GAMMA)] * 2
    assert all(item[1].ambiguous == () for item in pipeline.computed)
    found.facts_for("count_share", "Another part?", _Ask(), 12)  # a part of its own is extracted of its own
    assert len(pipeline.extracted) == 2


@pytest.mark.parametrize("reply, picked", [({"choice": "A"}, ALPHA), ({"choice": "Z"}, ALPHA), ({"choice": 3}, ALPHA),
                                           ({"other": "B"}, ALPHA), (None, ALPHA), ({"choice": "b"}, GAMMA)])
def test_a_reply_that_is_not_a_letter_of_the_list_takes_the_first_label(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply, picked) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(ambiguous=((ALPHA, GAMMA),)), [Fact("count", "n", 1, "count")])

    the_menu(tmp_path).facts_for("count_share", "Which?", _Ask(reply), 12)

    assert pipeline.computed[0][1].labels == (picked,)


def test_with_linked_ask_off_the_first_label_is_taken_and_no_call_is_made(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(ambiguous=((ALPHA, GAMMA),)), [Fact("count", "n", 1, "count")])
    ask = _Ask({"choice": "B"})

    the_menu(tmp_path, linked_ask=False).facts_for("count_share", "Which?", ask, 12)

    assert ask.calls == [] and pipeline.computed[0][1].labels == (ALPHA,)


def test_the_closed_choice_is_limited_to_the_groups_of_the_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = ((ALPHA, GAMMA), (BETA, ALPHA), (GAMMA, BETA))
    ask = _Ask({"choice": "B"}, {"choice": "B"}, {"choice": "B"})

    chosen = choose_labels(ask, Conditions(ambiguous=groups), "Which?", ChooseSettings(max_groups=2))

    assert len(ask.calls) == 2 and chosen.labels == (GAMMA, ALPHA, GAMMA) and chosen.ambiguous == ()
    assert choose_labels(None, Conditions(ambiguous=groups), "Which?").labels == (ALPHA, BETA, GAMMA)
    assert first_labels(Conditions(labels=(BETA,))).labels == (BETA,)


SEX_PERSON = LabelPick("person", "sex", ("2",), "Female")
SEX_DRIVER = LabelPick("vehicle", "driver_sex", ("2",), "Female")


def test_the_closed_choice_lists_each_candidate_with_its_table_and_field() -> None:
    ask = _Ask({"choice": "B"})

    chosen = choose_labels(ask, Conditions(ambiguous=((SEX_PERSON, SEX_DRIVER),)), "How many Female?")

    assert "A: Female (person.sex)" in ask.calls[0][0] and "B: Female (vehicle.driver_sex)" in ask.calls[0][0]
    assert chosen.labels == (SEX_DRIVER,)


@pytest.mark.parametrize("reply", [None, {"choice": "Z"}, {"x": 1}])
def test_a_reply_that_is_no_letter_takes_the_candidate_whose_field_the_part_names_else_the_first(reply) -> None:
    group = Conditions(ambiguous=((SEX_PERSON, SEX_DRIVER),))

    named = choose_labels(_Ask(reply), group, "How many Female by driver sex?")
    unnamed = choose_labels(_Ask(reply), group, "How many Female?")
    nothing = choose_labels(None, group, "How many Female by driver sex?")

    assert named.labels == (SEX_DRIVER,) and nothing.labels == (SEX_DRIVER,)
    assert unnamed.labels == (SEX_PERSON,)


def test_the_ways_between_the_tables_follow_the_facts_of_two_ways_only_when_the_battery_gave_facts(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = the_menu(tmp_path)

    two = found.facts_for("two_ways", "By each way?", _Ask(), 50)
    one = found.facts_for("count_share", "By each way?", _Ask(), 50)

    assert [fact.topic for fact in two][0] == "count" and "link" in {fact.topic for fact in two}
    assert "link" not in {fact.topic for fact in one}
    pipeline.facts = []
    assert [fact.topic for fact in found.facts_for("two_ways", "By each way?", _Ask(), 50)] == ["count"]


@pytest.mark.parametrize("cond", [Conditions(), Conditions(labels=(BETA,))])
def test_a_part_the_battery_gives_nothing_for_gets_one_fact_without_a_number_and_no_overview(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cond: Conditions) -> None:
    _Pipeline(monkeypatch, cond, [])

    facts = the_menu(tmp_path).facts_for("sum", "The sum of what?", _Ask(), 12)

    assert [(fact.value, fact.unit) for fact in facts] == [(None, "")]
    assert "no number" in facts[0].sentence and facts[0] is not None
    # Where it is about: the tables as a whole (no label, flag or range names a column) or the column of the label.
    assert (facts[0].refs == (RowRef("event"), RowRef("unit"), RowRef("member")) if not cond.labels
            else facts[0].refs == (RowRef("event", None, "kind"),))


def test_the_dates_windows_and_weekdays_of_the_part_are_counted_by_the_date_tools(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    morning = Window(time(7), time(9))
    cond = Conditions(dates=(date(2021, 3, 1),), windows=(morning,), weekdays=frozenset(range(5)))
    _Pipeline(monkeypatch, cond, [])
    found = the_menu(tmp_path, files=ALL | {"T4": VISIT})

    facts = found.facts_for("date_time", "Visits on the first of March?", _Ask(), 12)

    assert [fact.value for fact in facts] == [3, 3]  # that day; the morning on weekdays
    assert all("table visit" in fact.name for fact in facts)
    assert found.facts_for("date_time", "x", _Ask(), 12)[0].value == 3


def test_a_date_part_with_no_date_column_gets_no_number(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(dates=(date(2021, 3, 1),)), [])

    facts = the_menu(tmp_path).facts_for("date_time", "On the first of March?", _Ask(), 12)

    assert [fact.value for fact in facts] == [None] and "no number" in facts[0].sentence


def test_the_changes_of_the_key_in_the_part_are_counted_from_the_table_of_changes(tmp_path: Path) -> None:
    found = the_menu(tmp_path, files={"B1": BOOK, "T1": CHANGE})

    facts = found.facts_for("changes", "What changed for record 101?", _Ask(), 12)

    assert set(found.loaded.changes) == {"chg"}
    assert next(fact.value for fact in facts if fact.name.startswith("number of change rows")) == 2
    assert all(fact.sentence for fact in facts)


def test_the_row_of_a_key_in_the_part_is_looked_up_and_a_part_with_no_key_gets_no_number(tmp_path: Path) -> None:
    found = the_menu(tmp_path, files=ALL | {"T5": CHANGE})

    facts = found.facts_for("lookup", "Show event 3", _Ask(), 50)
    nothing = found.facts_for("lookup", "Show the event", _Ask(), 50)

    assert facts[0].topic == "lookup" and facts[0].value == 1 and "chg" not in " ".join(f.name for f in facts)
    assert [fact.value for fact in nothing] == [None]


def test_the_kinds_without_conditions_never_call_the_model(tmp_path: Path) -> None:
    found, ask = the_menu(tmp_path), _Ask({"choice": "A"})

    absent = found.facts_for("absent", "What is the weight of code 7 of kind in UTC?", ask, 12)
    weekday = found.facts_for("weekday_check", "Do the weekdays match?", ask, 12)
    overview = found.facts_for("overview", "Describe the data.", ask, 12)

    assert ask.calls == [] and {fact.name for fact in absent} == {"the time zone of the sources", "code 7"}
    assert all(fact.value is None and fact.sentence for fact in absent) and weekday == []
    assert overview[0].value == 10 and all(fact.sentence for fact in overview)


def test_the_conditions_are_read_from_the_whole_text_of_the_guides(tmp_path: Path,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(), [Fact("count", "n", 1, "count")])
    data, sources = data_folder(tmp_path, ALL)

    class Chunk:
        def __init__(self, text: str) -> None:
            self.piece = type("Piece", (), {"text": text})()

    class Guide:
        source_id = "none"
        chunks = [Chunk("Dates are dd/mm/yyyy."), Chunk("A morning is 07:00 to 09:00.")]

    found = LinkedProvider().recognize(make_question(tuple(ALL), "Beta?"), sources, data, [Guide()],
                                       settings(linked_ask=False))
    found.facts_for("count_share", "Beta?", _Ask(), 12)

    assert pipeline.extracted[0][2] == "Dates are dd/mm/yyyy.\nA morning is 07:00 to 09:00."
    assert pipeline.extracted[0][3] is not None  # the convention of the guide
    assert pipeline.computed[0][2] == pipeline.extracted[0][2]


def test_the_notes_say_that_the_facts_are_filtered_as_the_part_asks() -> None:
    assert "already filtered" in NOTES and "never use the number of all the rows" in NOTES


def test_the_notes_limit_the_filtering_to_the_battery_kinds_and_call_an_overview_the_whole_table() -> None:
    assert "battery" in NOTES and "overview" in NOTES and "whole table" in NOTES


def test_the_changes_of_a_part_are_cut_by_its_dates_and_its_variable_label(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = the_menu(tmp_path, files={"B1": BOOK, "T1": CHANGE})
    count = lambda facts: next(fact.value for fact in facts if fact.name.startswith("number of change rows"))
    text = "What changed for record 101?"

    _Pipeline(monkeypatch, Conditions(dates=(date(2021, 2, 10),)), [])
    assert count(found.facts_for("changes", text, _Ask(), 12)) == 1  # the end day itself is inside
    found._conditions_of.clear()
    _Pipeline(monkeypatch, Conditions(dates=(date(2021, 1, 5), date(2021, 2, 10))), [])
    assert count(found.facts_for("changes", text, _Ask(), 12)) == 2
    found._conditions_of.clear()
    _Pipeline(monkeypatch, Conditions(labels=(LabelPick("", "status", ("1",), "Open"),)), [])
    assert count(found.facts_for("changes", text, _Ask(), 12)) == 1  # the variable the label's field names


# End to end: the real extraction and the real battery, a fake model, the generic part-by-part path.

def test_a_part_with_a_label_and_a_count_kind_gets_a_filtered_number_in_its_sheet(
        tmp_path: Path, fake, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.families import answer as answer_module
    from genai_skopje.answering.run import RunInputs, read_predictions, run_questions
    from genai_skopje.model.server import ModelServer
    from answering.answerfixtures import chat, ready
    import io
    import json

    data, sources = data_folder(tmp_path, ALL)
    ready(fake, chat(json.dumps({"parts": [{"part": 1, "kinds": ["count_share"]}]})),
          chat(json.dumps({"answer": "There are 4 events of kind Beta.", "facts": ["F1"]})))
    monkeypatch.setattr(answer_module, "default_providers", lambda: (LinkedProvider(),))
    cfg = run_settings(fake.url, family_linked=True)
    inputs = RunInputs(data, None, sources, cfg, load_prompts(), "c" * 40, "gpu", "p", tmp_path / "trace.jsonl")
    out = io.StringIO()

    code = run_questions([make_question(tuple(ALL), "How many events of type Beta are there?")], inputs,
                         ModelServer(cfg.model), tmp_path / "run.jsonl", tmp_path / "predictions.json", out,
                         sleep=lambda seconds: None)

    assert code == 0, out.getvalue()
    sent = [body["messages"][1]["content"] for body in fake.bodies("/api/chat")]
    sheet = sent[1]
    assert "4 rows of table 'event' with kind = Beta (code 2)" in sheet and "Table 'event' has 10" not in sheet
    assert "10 rows" not in sheet
    assert "4 events of kind Beta" in read_predictions(tmp_path / "predictions.json")["q1"].text


def test_the_sentences_of_the_changes_show_the_label_of_a_code_of_the_variable(tmp_path: Path) -> None:
    coded = ("chg.csv", b"rec_id,field_name,old_value,new_value,changed_on\n201,kind,1,2,2021-01-01\n")
    found = the_menu(tmp_path, files={"B1": BOOK, "T1": EVENT, "T2": coded})

    facts = found.facts_for("changes", "What changed for record 201?", _Ask(), 12)

    assert "from 1 (Alpha) to 2 (Beta)" in facts[0].sentence
    assert found._label_of("kind", "9") == "Unknown" and found._label_of("nothing", "1") is None


def test_a_date_part_with_a_label_is_computed_with_both_conditions_by_the_battery(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(labels=(BETA,), windows=(Window(time(7), time(9)),), dates=(date(2021, 3, 1),))
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 2, "count")])

    facts = the_menu(tmp_path, files=ALL | {"T4": VISIT}).facts_for("date_time", "Beta visits in the morning?",
                                                                   _Ask(), 12)

    assert [fact.value for fact in facts] == [2]
    assert pipeline.computed[0][0] == "count_share" and pipeline.computed[0][1] is cond  # all the conditions together


def test_a_date_part_with_a_label_and_a_window_gives_the_number_with_both_from_the_real_battery(
        tmp_path: Path) -> None:
    events = ("event.csv", b"ev_key,kind,stamp\n1,2,2021-03-01 07:30:00\n2,2,2021-03-01 10:00:00\n"
                           b"3,1,2021-03-01 07:45:00\n4,2,2021-03-02 07:50:00\n")
    found = the_menu(tmp_path, files={"B1": BOOK, "T1": events})

    facts = found.facts_for("date_time", "How many events of type Beta are there between 07:00 and 09:00?", _Ask(), 12)

    assert facts and facts[0].value == 2 and "Beta" in facts[0].sentence  # rows 1 and 4, not 3 (Alpha) or 2 (10:00)


# The documents of the question are its guide (part B); the whole table when a part has no condition; places for facts
# without a number (part C); borrowed codes and a table of changes with one value column (part D).

RULES = ("rules.md", b"# Reading\nDates are dd/mm/yyyy.\n")
NOTE = ("notes.txt", b"A morning is 07:00 to 09:00.")
PAGE = ("page.html", b"<html><body><p>Sums only non-X.</p></body></html>")
DOCS = ALL | {"D1": RULES, "D2": NOTE, "D3": PAGE}


def guide_given(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, files: dict, guides=(), **changes: object):
    pipeline = _Pipeline(monkeypatch, Conditions(), [Fact("count", "n", 1, "count")])
    data, sources = data_folder(tmp_path, files)
    found = LinkedProvider().recognize(make_question(tuple(files), "Beta?"), sources, data, list(guides),
                                       settings(linked_ask=False, **changes))
    found.facts_for("count_share", "Beta?", _Ask(), 12)
    return pipeline, found


def record_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    read: list[str] = []
    original = provider_module.read_source

    def spy(data, source, *rest):
        read.append(source.source_id)
        return original(data, source, *rest)

    monkeypatch.setattr(provider_module, "read_source", spy)
    return read


def test_the_documents_of_the_question_are_read_as_its_guide_in_the_order_of_the_question(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, found = guide_given(tmp_path, monkeypatch, DOCS)

    text = pipeline.extracted[0][2]
    assert text.index("dd/mm/yyyy") < text.index("A morning is 07:00") < text.index("Sums only non-X.")
    assert pipeline.extracted[0][3] is provider_module.DateConvention.DMY  # the convention the document names
    assert pipeline.computed[0][2] == text and found.document_notes == ()


def test_the_guides_text_comes_before_the_documents_and_a_codebook_and_tables_are_never_read_as_documents(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = record_reads(monkeypatch)

    class Chunk:
        def __init__(self, text: str) -> None:
            self.piece = type("Piece", (), {"text": text})()

    class Guide:
        source_id = "none"
        chunks = [Chunk("Guide line.")]

    pipeline, _ = guide_given(tmp_path, monkeypatch, DOCS, guides=[Guide()])

    assert pipeline.extracted[0][2].startswith("Guide line.\n# Reading") and read == ["D1", "D2", "D3"]


def test_the_text_of_the_documents_is_cut_at_the_setting_and_a_question_without_documents_gets_the_guides_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, _ = guide_given(tmp_path, monkeypatch, DOCS, linked_documents_max_chars=12)
    assert len(pipeline.extracted[0][2]) == 12 and pipeline.extracted[0][2].startswith("# Reading")
    exact, _ = guide_given(tmp_path / "exact", monkeypatch, {"B1": BOOK, "T1": EVENT, "D2": NOTE},
                           linked_documents_max_chars=len(NOTE[1]))
    assert exact.extracted[-1][2] == NOTE[1].decode()
    none, _ = guide_given(tmp_path / "none", monkeypatch, ALL)
    assert none.extracted[-1][2] == ""


def test_a_document_that_cannot_be_read_is_skipped_and_noted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    broken = ("broken.pdf", b"%PDF-1.4 this is not a pdf")
    pipeline, found = guide_given(tmp_path, monkeypatch, DOCS | {"D0": broken})

    assert "Dates are dd/mm/yyyy." in pipeline.extracted[0][2]
    assert len(found.document_notes) == 1 and "D0" in found.document_notes[0]


def test_the_documents_are_read_once_for_the_same_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    read = record_reads(monkeypatch)
    data, sources = data_folder(tmp_path, DOCS)
    for _ in range(2):
        LinkedProvider().recognize(make_question(tuple(DOCS), "Beta?"), sources, data, [], settings(linked_ask=False))
    assert read == ["D1", "D2", "D3"]  # the second recognition took the text from the cache


VISIT_DMY = ("visit.csv", b"id,stamp\n1,13/03/2021 07:30:00\n2,02/03/2021 08:15:00\n")
VISIT_MDY = ("visit.csv", b"id,stamp\n1,03/13/2021 07:30:00\n2,02/03/2021 08:15:00\n")
VISIT_BOTH = ("visit.csv", b"id,stamp\n1,07/09/2021 07:30:00\n2,02/03/2021 08:15:00\n")


@pytest.mark.parametrize("visit, expected", [(VISIT_DMY, "DMY"), (VISIT_MDY, "MDY"), (VISIT_BOTH, None)])
def test_without_a_convention_in_the_documents_the_dates_of_the_data_give_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visit, expected) -> None:
    pipeline, _ = guide_given(tmp_path, monkeypatch, ALL | {"V1": visit})
    assert pipeline.extracted[0][3] == (None if expected is None else provider_module.DateConvention[expected])


def test_a_convention_in_the_documents_wins_over_the_dates_of_the_data(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline, _ = guide_given(tmp_path, monkeypatch, ALL | {"V1": VISIT_DMY, "D4": ("fmt.txt", b"Dates: mm/dd/yyyy.")})
    assert pipeline.extracted[0][3] is provider_module.DateConvention.MDY


def test_a_part_with_no_condition_gets_the_whole_table_facts_instead_of_no_number(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(), [])
    found = the_menu(tmp_path)

    facts = found.facts_for("count_share", "How many records are there?", _Ask(), 50)
    by_name = {fact.name: fact.value for fact in facts}
    assert by_name["number of rows of table event"] == 10 and by_name["number of rows of table member"] == 25
    assert by_name["number of distinct values of ev_key in table event"] == 10
    assert all(fact.value is not None and "whole table" in fact.note for fact in facts)
    # Only the count kind does it: a part with a condition the battery cannot count gets it too, the top table first.
    assert [fact.value for fact in found.facts_for("sum", "The sum?", _Ask(), 12)] == [None]
    found._conditions_of.clear()
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [])
    held = found.facts_for("count_share", "Beta?", _Ask(), 12)
    assert held[0].name == "number of rows of table event" and held[0].value == 10 and "in all" in held[0].sentence
    assert all(fact.value is not None for fact in held)


def test_a_fact_without_a_number_carries_the_codebook_row_of_its_label_and_the_column_it_is_about(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    picked = replace(BETA, ref=RowRef("survey_codes:Codes", 3))
    ranged = NumberRange("age", 0, 5, text="under 5")
    _Pipeline(monkeypatch, Conditions(labels=(picked,), ranges=(ranged,)), [])

    facts = the_menu(tmp_path).facts_for("sum", "The sum?", _Ask(), 12)

    assert [fact.value for fact in facts] == [None]
    assert facts[0].refs == (RowRef("survey_codes:Codes", 3), RowRef("event", None, "kind"),
                             RowRef("member", None, "age"))


def test_a_fact_without_a_number_of_a_kind_without_conditions_carries_the_tables(tmp_path: Path) -> None:
    found = the_menu(tmp_path)
    absent = found.facts_for("absent", "What is it in UTC?", _Ask(), 12)
    assert absent and all(fact.value is None and fact.refs == (RowRef("event"), RowRef("unit"), RowRef("member"))
                          for fact in absent)
    overview = found.facts_for("overview", "Describe the data.", _Ask(), 50)
    assert all(fact.refs for fact in overview)


def test_the_codes_of_a_field_named_for_another_table_reach_the_tables_that_have_the_column(tmp_path: Path) -> None:
    other = workbook({"Codes": {1: ["Table", "Variable", "Code", "Meaning"],
                                2: ["incident", "kind", 1, "Alpha"], 3: ["incident", "kind", 2, "Beta"],
                                4: ["incident", "kind", 9, "Unknown"]}})
    found, _ = recognize(tmp_path, {"B1": ("survey_codes.xlsx", other), "T1": EVENT})

    assert found is not None
    assert found.loaded.tables.code_map("event", "kind")["2"] == "Beta"
    assert found.loaded.tables.missing_codes("event", "kind") == frozenset({"9"})
    assert found.loaded.codebook.entries_of("event", "kind")["2"][0].row == 3  # the row of the workbook


def test_a_long_form_table_of_one_value_column_is_a_table_of_changes_and_counts_all_its_rows(
        tmp_path: Path) -> None:
    long_form = ("chg.csv", b"rec_id,variable,value,date\n1,status,open,2021-01-05\n1,owner,ann,2021-02-10\n"
                            b"2,status,closed,2021-03-01\n")
    found, _ = recognize(tmp_path, {"B1": BOOK, "T1": EVENT, "T2": long_form})

    assert set(found.loaded.changes) == {"chg"} and found.loaded.changes["chg"].new == "value"
    facts = found.facts_for("changes", "How many changes are there?", _Ask(), 12)
    assert next(fact.value for fact in facts if fact.name.startswith("number of change rows")) == 3


# The program decides the type of a part; the model's kind is only a hint (J2, 1.12.2026). Invented tables and words.

CHANGE_FILES = ALL | {"T4": CHANGE}


def kinds_run(pipeline: _Pipeline) -> list[str]:
    return [item[0] for item in pipeline.computed]


def test_keys_found_in_the_part_give_the_row_with_its_labels_and_linked_rows_before_the_kind_the_model_picked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    keys = (("member", "ev_key", "3"), ("member", "sub_no", "3"), ("member", "age", "4"))
    _Pipeline(monkeypatch, Conditions(keys=keys), [Fact("count", "n", 4, "count")])

    facts = the_menu(tmp_path).facts_for("count_share", "Who is member 4 of unit 3?", _Ask(), 50)

    assert facts[0].topic == "lookup" and facts[0].value == 1
    row = next(fact for fact in facts if fact.name.startswith("row ") and "member" in fact.name)
    assert "grp=2 (Right)" in row.value
    assert facts[-1].value == 4  # the model's kind follows


def test_keys_in_a_table_of_changes_give_its_changes_and_not_a_lookup(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(keys=(("chg", "rec_id", "101"),)), [])

    facts = the_menu(tmp_path, files=CHANGE_FILES).facts_for("lookup", "What happened to record 101?", _Ask(), 50)

    assert {fact.topic for fact in facts} == {"change"}
    assert [fact.value for fact in facts if fact.name.startswith("number of change rows in table")] == [2]


def test_a_change_word_and_a_table_of_changes_make_the_part_a_change_part_whatever_kind_was_picked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = the_menu(tmp_path, files=CHANGE_FILES)

    changed = found.facts_for("count_share", "How many values were revised?", _Ask(), 50)
    plain = found.facts_for("count_share", "How many Beta events?", _Ask(), 50)

    assert changed[0].topic == "change" and changed[-1].value == 4
    assert "change" not in {fact.topic for fact in plain}


def test_a_change_word_without_a_table_of_changes_changes_nothing(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])

    facts = the_menu(tmp_path).facts_for("count_share", "How many values were revised?", _Ask(), 50)

    assert [fact.value for fact in facts] == [4] and kinds_run(pipeline) == ["count_share"]


def test_words_of_two_ways_make_two_ways_come_first_and_a_sum_word_needs_a_numeric_column_named_in_the_part(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = the_menu(tmp_path)

    found.facts_for("count_share", "Compare the events of both units?", _Ask(), 50)
    found.facts_for("count_share", "What is the total prob of the events?", _Ask(), 50)
    found.facts_for("count_share", "What is the total of the apples?", _Ask(), 50)

    assert kinds_run(pipeline) == ["two_ways", "count_share", "sum", "count_share", "count_share"]


def test_a_part_with_no_type_and_a_guide_word_gets_no_facts_for_the_guide_to_answer(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(), [Fact("count", "n", 4, "count")])
    found = the_menu(tmp_path)

    assert found.facts_for("count_share", "What is missing from the sources?", _Ask(), 50) == []
    assert found.facts_for("overview", "What is missing from the sources?", _Ask(), 50) != []
    assert pipeline.computed == []


def test_the_program_types_a_part_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    real = provider_module.part_types
    monkeypatch.setattr(provider_module, "part_types", lambda *args, **kw: calls.append(args) or real(*args, **kw))
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = the_menu(tmp_path)

    found.facts_for("count_share", "Does the day disagree with the calendar?", _Ask(), 50)
    found.facts_for("sum", "Does the day disagree with the calendar?", _Ask(), 50)

    assert len(calls) == 1


class _ByKind(_Pipeline):
    """A battery stub that gives the facts of each kind its own."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cond: Conditions, by_kind: dict) -> None:
        super().__init__(monkeypatch, cond, [])
        self.by_kind = by_kind

    def battery(self, ts, cond, kind, guide, settings=None, *, part="", convention=None):
        self.computed.append((kind, cond, guide))
        return list(self.by_kind.get(kind, []))


def test_two_ways_that_give_no_number_fall_back_to_count_share_and_say_why(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _ByKind(monkeypatch, Conditions(labels=(BETA,)), {"count_share": [Fact("count", "n", 4, "count")]})

    facts = the_menu(tmp_path, files={"B1": BOOK, "T1": EVENT}).facts_for("two_ways", "Both ways?", _Ask(), 50)

    assert kinds_run(pipeline)[:2] == ["two_ways", "count_share"]
    assert facts[0].value is None and "not possible" in facts[0].sentence and "one table" in facts[0].sentence
    assert 4 in [fact.value for fact in facts[1:]]


def test_two_ways_with_no_condition_and_no_number_fall_back_to_the_whole_table_and_say_why(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _ByKind(monkeypatch, Conditions(), {})

    facts = the_menu(tmp_path).facts_for("two_ways", "How many are there?", _Ask(), 50)

    assert facts[0].value is None and "names no condition" in facts[0].sentence
    assert {fact.value for fact in facts[1:]} >= {10, 15, 25}  # the rows of the three tables, all rows


def test_two_ways_with_a_number_stay_as_they_were(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])

    facts = the_menu(tmp_path).facts_for("two_ways", "Events?", _Ask(), 50)

    assert kinds_run(pipeline) == ["two_ways"] and facts[0].value == 4


RANGE_CHOICES = ((("member", "age"), ("event", "prob")),)


def test_a_range_with_no_column_gets_its_column_from_the_closed_choice_and_its_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(ranges=(NumberRange("", None, 5.0, text="under 5"),), range_choices=RANGE_CHOICES)
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 4, "count")])
    ask = _Ask({"choice": "B"})

    found = the_menu(tmp_path)
    found.facts_for("count_share", "How many are under 5?", ask, 50)
    found.facts_for("sum", "How many are under 5?", ask, 50)

    done = pipeline.computed[0][1]
    # The candidates are offered with the column of the top table (event) first: B is the column of the other table.
    assert (done.ranges[0].column, done.range_tables) == ("age", ("member",)) and done.range_choices == ((),)
    assert len(ask.calls) == 1 and "A: event.prob" in ask.calls[0][0] and "B: member.age" in ask.calls[0][0]
    assert "under 5" in ask.calls[0][0]


def test_with_linked_ask_off_a_range_takes_its_first_candidate_column(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(ranges=(NumberRange("", None, 5.0, text="under 5"),), range_choices=RANGE_CHOICES)
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 4, "count")])
    ask = _Ask({"choice": "B"})

    the_menu(tmp_path, linked_ask=False).facts_for("count_share", "How many are under 5?", ask, 50)

    assert ask.calls == [] and pipeline.computed[0][1].ranges[0].column == "prob"  # the top table's column first
    assert pipeline.computed[0][1].range_tables == ("event",)


# K2 (1.12.2026): the part alone decides the type, the order of the candidates, one count per date, the whole table.

def with_context(tmp_path: Path, context: str, guides=(), files: dict | None = None, **changes: object):
    files = files or ALL
    data, sources = data_folder(tmp_path, files)
    question = make_question(tuple(files), "Beta?", context=context)
    return LinkedProvider().recognize(question, sources, data, list(guides),
                                      settings(**({"linked_ask": False} | changes)))


def test_a_word_of_the_context_never_decides_the_type_of_a_part(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = with_context(tmp_path, "The weekday is checked against the calendar; a revision and both ways, a total.")

    assert found._types("How many Beta events?", _Ask()) == ([], ["count_share"], False)
    assert found._types("Does the day disagree with the calendar?", _Ask())[0] == ["weekday_check"]
    assert [fact.value for fact in found.facts_for("count_share", "How many Beta events?", _Ask(), 12)] == [4]


class _Chunk:
    def __init__(self, text: str) -> None:
        self.piece = type("Piece", (), {"text": text})()


class _GuideOf:
    source_id = "none"

    def __init__(self, *texts: str) -> None:
        self.chunks = [_Chunk(text) for text in texts]


LEFT_EVENT = LabelPick("event", "kind", ("1",), "Left")
LEFT_MEMBER = LabelPick("member", "grp", ("1",), "Left")


def test_labels_the_program_cannot_decide_between_take_the_field_the_documents_name_then_the_top_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(ambiguous=((LEFT_MEMBER, LEFT_EVENT),))
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 4, "count")])

    with_context(tmp_path, "").facts_for("count_share", "How many Left?", _Ask(), 12)
    with_context(tmp_path, "", [_GuideOf("Each member is on a side: the grp is Left or Right.")]).facts_for(
        "count_share", "How many Left?", _Ask(), 12)

    assert [run[1].labels for run in pipeline.computed] == [(LEFT_EVENT,), (LEFT_MEMBER,)]


def test_the_model_is_offered_the_candidates_in_the_order_of_the_first_choice(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(ambiguous=((LEFT_MEMBER, LEFT_EVENT),)), [Fact("count", "n", 4, "count")])
    ask = _Ask({"choice": "B"})

    with_context(tmp_path, "", linked_ask=True).facts_for("count_share", "How many Left?", ask, 12)

    assert "A: Left (event.kind)" in ask.calls[0][0] and "B: Left (member.grp)" in ask.calls[0][0]
    assert pipeline.computed[0][1].labels == (LEFT_MEMBER,)


def test_several_dates_of_a_part_give_one_count_per_date_each_naming_its_date_and_how_it_was_read(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cond = Conditions(labels=(BETA,), dates=(date(2024, 6, 5), date(2031, 5, 4)))
    pipeline = _Pipeline(monkeypatch, cond, [Fact("count", "n", 4, "count")])
    found = with_context(tmp_path, "", [_GuideOf("Dates are dd/mm/yyyy.")])

    facts = found.facts_for("count_share", "Beta events on 05/06/2024 and on 04/05/2031?", _Ask(), 12)

    assert {run[1].dates for run in pipeline.computed} == {(date(2024, 6, 5),), (date(2031, 5, 4),)}
    assert [fact.name for fact in facts] == ["n [date 05/06/2024 read day-first = 5 June 2024]",
                                             "n [date 04/05/2031 read day-first = 4 May 2031]"]
    assert facts[1].sentence == "For the date 04/05/2031 read day-first = 4 May 2031: n: 4 count."
    # the same through the date kind, with a label: the battery per date too
    again = found.facts_for("date_time", "Beta events on 05/06/2024 and on 04/05/2031?", _Ask(), 12)
    assert [fact.value for fact in again].count(4) == 2 and len(again) == 2


def test_a_date_part_with_no_label_counts_each_date_with_the_date_tools_and_the_windows_once(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    days = (date(2021, 3, 1), date(2021, 3, 2))
    _Pipeline(monkeypatch, Conditions(dates=days, windows=(Window(time(7), time(9)),)), [])
    found = with_context(tmp_path, "", [_GuideOf("Dates are yyyy-mm-dd.")], files=ALL | {"T4": VISIT})

    facts = found.facts_for("date_time", "Visits on 2021-03-01 and 2021-03-02 in the morning?", _Ask(), 12)

    assert [fact.value for fact in facts] == [3, 1, 4]  # the first day, the second day, the morning (all days)
    assert "[date 2021-03-01 read year-first = 1 March 2021]" in facts[0].name
    assert "[date 2021-03-02 read year-first = 2 March 2021]" in facts[1].name and "[date" not in facts[2].name


def test_a_count_part_with_no_condition_and_no_type_starts_with_the_whole_top_table(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(), [Fact("count", "something else", 7, "count")])
    found = with_context(tmp_path, "")

    facts = found.facts_for("count_share", "How many are there?", _Ask(), 12)

    assert facts[0].name == "number of rows of table event" and facts[0].value == 10
    assert facts[-1].name == "something else" and facts[0].note == "whole table: the part names no condition"
    # a part with a condition keeps the battery's facts alone
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "something else", 7, "count")])
    other = with_context(tmp_path / "again", "")
    assert [f.name for f in other.facts_for("count_share", "Beta?", _Ask(), 12)] == ["something else"]


def test_a_noun_the_part_ranks_by_that_the_sources_lack_gives_a_fact_that_says_so(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [Fact("count", "n", 4, "count")])
    found = with_context(tmp_path, "Per zebra is the context.")

    facts = found.facts_for("count_share", "Rank the zebras by the number of Beta events.", _Ask(), 12)

    assert [fact.name for fact in facts] == ["the sources have no column for zebra", "n"]
    assert facts[0].value is None and "no column for zebra" in facts[0].sentence and facts[0].refs
    assert [f.name for f in found.facts_for("count_share", "Beta events per event?", _Ask(), 12)] == ["n"]


def test_the_whole_table_count_comes_first_for_the_top_table_that_is_linked_to_another_table() -> None:
    from types import SimpleNamespace
    from genai_skopje.linked.table import Table, TableSet
    tables = TableSet({"aaa_notes": Table.from_csv_text("aaa_notes", "note_id,text\n1,x\n2,y\n3,z\n"),
                       "parent": Table.from_csv_text("parent", "ev_key,v\n1,a\n2,b\n3,c\n4,d\n"),
                       "child": Table.from_csv_text("child", "ev_key,w\n1,a\n1,b\n2,c\n")})
    found = provider_module._Recognized._whole(SimpleNamespace(loaded=SimpleNamespace(tables=tables)))
    assert found[0].name == "number of rows of table parent" and found[0].value == 4
    assert {fact.name for fact in found} >= {"number of rows of table aaa_notes", "number of rows of table child"}


# Typed routing (F03 part 10, 1.12.2026): the type of a part, by the program, picks the facts that come first. The two
# modules (`params`, `typed`) are replaced by stubs here, so that the routing is tested alone.

@pytest.fixture(autouse=True)
def no_typed_routing(monkeypatch: pytest.MonkeyPatch):
    """Every other test of this file runs the general path: the type of a part is never recognised."""
    stub(monkeypatch, "params", TYPES=TYPES, PartParams=PartParams, params_of=lambda *args: PartParams(type=""))


class _Typed:
    """Stubs of `params_of` and `typed.facts_of`: the type and the facts to give, and what they were called with."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, kind: str, facts: list[Fact], **fields) -> None:
        self.kind, self.facts, self.params_calls, self.facts_calls, self.parts = kind, facts, [], [], []
        self.fields = fields
        stub(monkeypatch, "params", TYPES=TYPES, PartParams=PartParams, params_of=self.params_of)
        stub(monkeypatch, "typed", facts_of=self.facts_of)

    def params_of(self, part, context, guide, ts, codebook, relations, convention, *rest):
        self.params_calls.append((part, context, guide, ts, codebook, relations, convention))
        return PartParams(type=self.kind, **self.fields)

    def facts_of(self, ts, codebook, p, relations, convention, part=""):
        self.facts_calls.append((ts, codebook, p, relations, convention))
        self.parts.append(part)
        return list(self.facts)


GENERAL = Fact("count", "general", 4, "count")
TYPED = Fact("count", "typed", 7, "count", (RowRef("event", 1),))


def test_a_typed_part_gets_its_typed_facts_first_then_the_general_ones_and_the_kind_of_the_model_does_not_matter(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    typed = _Typed(monkeypatch, "count", [TYPED])
    found = the_menu(tmp_path)

    assert [fact.name for fact in found.facts_for("count_share", "How many Beta events?", _Ask(), 12)] == [
        "typed", "general"]
    for kind in ("lookup", "overview"):
        assert found.facts_for(kind, "How many Beta events?", _Ask(), 12)[0].name == "typed"
    assert len(typed.params_calls) == 1 and len(typed.facts_calls) == 1  # once per part, kept


def test_the_typed_modules_get_the_part_its_context_the_guide_the_tables_the_codebook_the_ways_and_the_convention(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.linked.relations import relations
    _Pipeline(monkeypatch, Conditions(), [])
    typed = _Typed(monkeypatch, "count", [TYPED])
    files = ALL | {"D1": ("rules.md", b"# Reading\nDates are dd/mm/yyyy.\n")}
    data, sources = data_folder(tmp_path, files)
    question = make_question(tuple(files), "Left and Beta", context="Some context.")
    found = LinkedProvider().recognize(question, sources, data, [], settings())

    found.facts_for("count_share", "What share of members is Left?", _Ask(), 12)

    part, context, guide, tables, codebook, ways, convention = typed.params_calls[0]
    assert (part, context) == ("What share of members is Left?", "Some context.")
    assert "dd/mm/yyyy" in guide and tables is found.loaded.tables and codebook is found.loaded.codebook
    assert ways == relations(tables) and convention is found.convention
    ts, book, params, ways_given, convention_given = typed.facts_calls[0]
    assert (ts, book, params.type, ways_given, convention_given) == (tables, codebook, "count", ways, convention)
    assert typed.parts == ["What share of members is Left?"]  # a lookup names the columns it asks in the part


def test_repeated_typed_facts_are_dropped_before_the_cut_so_the_room_they_took_goes_to_the_general_ones(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    _Typed(monkeypatch, "count", [TYPED, TYPED])

    facts = the_menu(tmp_path).facts_for("count_share", "Beta events?", _Ask(), 2)

    assert [fact.name for fact in facts] == ["typed", "general"]


def test_the_general_facts_are_not_computed_when_the_typed_ones_already_fill_the_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    many = [Fact("count", f"typed {n}", n, "count", (RowRef("event"),)) for n in range(3)]
    _Typed(monkeypatch, "count", many)
    found = the_menu(tmp_path)

    exact = found.facts_for("count_share", "Beta events?", _Ask(), 3)
    assert [fact.name for fact in exact] == ["typed 0", "typed 1", "typed 2"] and pipeline.computed == []
    above = found.facts_for("count_share", "Beta events?", _Ask(), 4)
    assert [fact.name for fact in above] == ["typed 0", "typed 1", "typed 2", "general"]
    assert [fact.name for fact in found.facts_for("count_share", "Beta events?", _Ask(), 2)] == ["typed 0", "typed 1"]


def test_a_part_of_the_type_guide_gets_no_facts_and_the_general_path_is_not_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    typed = _Typed(monkeypatch, "guide", [TYPED])

    assert the_menu(tmp_path).facts_for("count_share", "How should the dates be read?", _Ask(), 12) == []
    assert pipeline.computed == [] and typed.facts_calls == []


def test_a_part_of_the_type_missing_gets_the_facts_of_what_the_sources_do_not_contain(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    typed = _Typed(monkeypatch, "missing", [TYPED])
    found = with_context(tmp_path, "Per zebra is the context.")

    facts = found.facts_for("count_share", "Rank the zebras by the number of Beta events.", _Ask(), 12)

    assert [fact.name for fact in facts] == ["the sources have no column for zebra", "general"]  # the missing fact once
    assert typed.facts_calls == [] and facts[0].value is None and facts[0].refs


def _timed_menu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kinds: list[str], **fields):
    """A menu whose part is of the type missing and names a date, a window or a weekday (`fields`); its general path
    gives three facts and records the kind it was asked for."""
    _Typed(monkeypatch, "missing", [TYPED], **fields)
    found = with_context(tmp_path, "Per zebra is the context.")
    gave = [provider_module.with_sentence(Fact("count", name, 1, "count"))
            for name in ("day one", "day two", "day three")]

    def general(self, kind, part, ask, limit):
        kinds.append(kind)
        return gave[:limit]

    monkeypatch.setattr(type(found), "_general_facts", general)
    return found


def test_a_part_of_the_type_missing_that_names_a_date_gets_the_date_facts_of_the_general_path_before_the_gap(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kinds: list[str] = []
    found = _timed_menu(tmp_path, monkeypatch, kinds, dates=(("03/03/2031", date(2031, 3, 3)),))

    facts = found.facts_for("count_share", "Rank the zebras by the Beta events of 03/03/2031.", _Ask(), 12)

    assert [fact.name for fact in facts] == ["day one", "day two", "day three", "the sources have no column for zebra"]
    assert kinds[0] == "date_time"


def test_the_gap_facts_of_a_missing_part_keep_their_room_when_the_date_facts_would_fill_the_limit(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    found = _timed_menu(tmp_path, monkeypatch, [], weekdays=frozenset({6}))

    two = found.facts_for("count_share", "Rank the zebras by the Beta events on Sundays.", _Ask(), 2)
    one = found.facts_for("count_share", "Rank the zebras by the Beta events on Sundays.", _Ask(), 1)

    assert [fact.name for fact in two] == ["day one", "the sources have no column for zebra"]
    assert [fact.name for fact in one] == ["the sources have no column for zebra"]


def test_a_part_of_the_type_missing_with_no_date_window_or_weekday_asks_the_general_path_for_its_own_kind_only(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kinds: list[str] = []
    found = _timed_menu(tmp_path, monkeypatch, kinds)

    facts = found.facts_for("overview", "Rank the zebras by the number of Beta events.", _Ask(), 12)

    assert [fact.name for fact in facts][0] == "the sources have no column for zebra"
    assert set(kinds) == {"overview"}


def test_a_part_with_no_recognised_type_gets_the_general_path_alone(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    typed = _Typed(monkeypatch, "", [TYPED])

    assert [fact.name for fact in the_menu(tmp_path).facts_for("count_share", "Beta events?", _Ask(), 12)] == ["general"]
    other = _Typed(monkeypatch, "invented", [TYPED])
    assert [fact.name for fact in the_menu(tmp_path / "b").facts_for("count_share", "Beta?", _Ask(), 12)] == ["general"]
    assert typed.facts_calls == [] and other.facts_calls == []


def test_without_the_typed_modules_the_general_path_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    monkeypatch.setitem(sys.modules, "genai_skopje.linked.params", None)  # an import of it fails

    assert [fact.name for fact in the_menu(tmp_path).facts_for("count_share", "Beta events?", _Ask(), 12)] == ["general"]


def test_typed_facts_with_no_number_get_the_tables_as_their_place_and_the_no_number_fact_of_the_general_path_is_left_out(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [])  # the general path finds nothing: its NOT_COMPUTED fact
    _Typed(monkeypatch, "sum", [Fact("sum", "total", None, "", (), "no column")])

    facts = the_menu(tmp_path).facts_for("sum", "The sum of Beta events?", _Ask(), 12)

    assert [fact.name for fact in facts] == ["total"]
    assert facts[0].refs == (RowRef("event"), RowRef("unit"), RowRef("member")) and facts[0].sentence

    _Typed(monkeypatch, "sum", [])  # typed gives nothing: the general path keeps its own no-number fact
    again = the_menu(tmp_path / "again").facts_for("sum", "The sum of Beta events?", _Ask(), 12)
    assert [fact.name for fact in again] == [provider_module.NOT_COMPUTED.name]


def test_a_fact_both_paths_give_is_given_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _Pipeline(monkeypatch, Conditions(labels=(BETA,)), [GENERAL])
    _Typed(monkeypatch, "count", [GENERAL, TYPED])

    facts = the_menu(tmp_path).facts_for("count_share", "Beta events?", _Ask(), 12)

    assert [fact.name for fact in facts] == ["general", "typed"]


def test_a_count_part_gets_the_typed_count_first_from_the_real_modules_end_to_end(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from genai_skopje.linked import params
    if not hasattr(params, "params_of") or not (Path(params.__file__).parent / "typed.py").exists():
        pytest.skip("params_of or typed have not landed")
    for name in ("params", "typed"):
        monkeypatch.delitem(sys.modules, f"genai_skopje.linked.{name}", raising=False)
    found = the_menu(tmp_path, text="How many events of type Beta are there?")

    facts = found.facts_for("count_share", "How many events of type Beta are there?", _Ask(), 12)

    # the first fact holds the rows (2, 3, 7 and 8 of the event table) and the distinct keys; the count follows
    assert facts[0].name == "main numbers of the part (count)" and "Beta" in facts[0].sentence
    assert facts[0].keys == ("4",)
    assert facts[1].value == 4 and "Beta" in facts[1].sentence
