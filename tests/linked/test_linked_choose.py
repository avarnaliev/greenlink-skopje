"""The closed choice of the column of a range (J2, 1.12.2026): the model picks among two or three candidate columns by
letter; invented names."""

from genai_skopje.answering.prompts import load_prompts
from genai_skopje.linked.choose import ChooseSettings, choose_columns, choose_labels, first_labels, open_ranges
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange

LEFT = LabelPick("member", "grp", ("1",), "Left")
RIGHT = LabelPick("member", "grp", ("2",), "Right")
CHOICES = ((("member", "age"), ("event", "prob"), ("unit", "size")),)
COND = Conditions(ranges=(NumberRange("", None, 5.0, text="under 5"),), range_choices=CHOICES)


class Ask:
    def __init__(self, *replies) -> None:
        self.prompts, self.replies, self.calls = load_prompts(), list(replies), []

    def __call__(self, system, prompt, schema, max_tokens):
        self.calls.append((prompt, schema))
        return self.replies.pop(0) if self.replies else None


def test_a_range_without_a_column_and_with_candidates_is_open_and_one_with_a_column_is_not() -> None:
    both = Conditions(ranges=(NumberRange("age", None, 5.0), NumberRange("", 1.0, None)),
                      range_choices=((), (("a", "x"),)))
    assert open_ranges(both) == [1] and open_ranges(Conditions(ranges=(NumberRange("", 1.0),))) == []


def test_the_model_picks_one_candidate_by_letter_and_the_range_gets_its_column_and_table() -> None:
    ask = Ask({"choice": "C"})

    chosen = choose_columns(ask, COND, "How many are under 5?")

    assert chosen.ranges[0].column == "size" and chosen.range_tables == ("unit",) and chosen.range_choices == ((),)
    assert "C: unit.size" in ask.calls[0][0] and ask.calls[0][1]["properties"]["choice"]["enum"] == ["A", "B", "C"]


def test_no_reply_a_wrong_letter_or_no_call_takes_the_first_candidate() -> None:
    for ask in (Ask(None), Ask({"choice": "Z"}), None):
        assert choose_columns(ask, COND, "Under 5?").ranges[0].column == "age"


def test_a_single_candidate_is_taken_without_a_call() -> None:
    ask = Ask({"choice": "B"})
    cond = Conditions(ranges=(NumberRange("", None, 5.0),), range_choices=((("member", "age"),),))

    assert choose_columns(ask, cond, "Under 5?").ranges[0].column == "age" and ask.calls == []


def test_the_labels_and_the_ranges_share_the_budget_of_calls_of_the_part() -> None:
    cond = Conditions(ambiguous=((LEFT, RIGHT),), ranges=COND.ranges, range_choices=CHOICES)
    ask = Ask({"choice": "B"}, {"choice": "B"})

    chosen = choose_labels(ask, cond, "Which?", ChooseSettings(max_groups=1))

    assert len(ask.calls) == 1 and chosen.labels == (RIGHT,) and chosen.ranges[0].column == "age"
    ask = Ask({"choice": "B"}, {"choice": "C"})
    chosen = choose_labels(ask, cond, "Which?", ChooseSettings(max_groups=2))
    assert len(ask.calls) == 2 and chosen.ranges[0].column == "size"


def test_first_labels_also_takes_the_first_column_of_an_open_range_and_a_second_range_is_left_alone() -> None:
    cond = Conditions(ranges=(*COND.ranges, NumberRange("age", 1.0)), range_choices=(*CHOICES, ()),
                      range_tables=("", "member"))
    done = first_labels(cond)
    assert [item.column for item in done.ranges] == ["age", "age"] and done.range_tables == ("member", "member")


# The first choice for ambiguous candidates (K2, 1.12.2026): the field the documents name, the top table, the rest.

def test_the_top_tables_are_the_tables_whose_key_is_the_shortest_way_and_every_table_when_there_is_no_way():
    from genai_skopje.linked.choose import top_tables
    from genai_skopje.linked.table import Table, TableSet
    from tablefixtures import small_set
    assert top_tables(small_set()) == ["event"]
    alone = TableSet({"b": Table("b", {"x": ["1"]}), "a": Table("a", {"y": ["2"]})})
    assert top_tables(alone) == ["a", "b"]


def test_labels_are_ordered_by_the_documents_then_the_top_table_then_the_rest_and_the_order_is_offered_to_the_model():
    from genai_skopje.linked.choose import order_candidates
    left_member = LabelPick("member", "grp", ("1",), "Left")
    left_event = LabelPick("event", "kind", ("1",), "Left")
    left_unit = LabelPick("unit", "side", ("1",), "Left")
    cond = Conditions(ambiguous=((left_member, left_unit, left_event),))

    plain = order_candidates(cond, "nothing useful here", ["event"])
    named = order_candidates(cond, "The side of each unit is recorded.", ["event"])
    plural = order_candidates(cond, "Many sides were recorded.", ["event"])

    assert plain.ambiguous == ((left_event, left_member, left_unit),)  # the top table first, the rest as they were
    assert named.ambiguous == ((left_unit, left_event, left_member),) == plural.ambiguous
    ask = Ask({"choice": "A"})
    assert choose_labels(ask, named, "Which Left?").labels == (left_unit,)
    assert "A: Left (unit.side)" in ask.calls[0][0]
    assert first_labels(named).labels == (left_unit,)


def test_the_candidate_columns_of_a_range_are_ordered_the_same_way_and_a_field_of_many_words_needs_all_of_them():
    from genai_skopje.linked.choose import order_candidates
    cond = Conditions(ranges=(NumberRange("", None, 5.0),),
                      range_choices=((("member", "age"), ("unit", "size_band"), ("event", "prob")),))

    assert order_candidates(cond, "", ["event"]).range_choices == ((("event", "prob"), ("member", "age"),
                                                                    ("unit", "size_band")),)
    assert order_candidates(cond, "ages", ["event"]).range_choices[0][0] == ("member", "age")
    assert order_candidates(cond, "the size only", ["event"]).range_choices[0][0] == ("event", "prob")
    assert order_candidates(cond, "the size band", ["event"]).range_choices[0][0] == ("unit", "size_band")
    assert order_candidates(Conditions(), "x", []) == Conditions()
