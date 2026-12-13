"""The type of a part of a question, on invented questions in neutral words (tests/tables/classifyquestions.py) and the
invented tables of tests/tables/queryfixtures.py."""

import pytest
from tables.classifyquestions import OFF_TOPIC, QUESTIONS
from tables.queryfixtures import context, shop_context

from genai_skopje.tables.classify import MERGED, best_member, classify, classify_member, scores
from genai_skopje.tables.query import read_query, running_columns, subkey_words, type_words


def typed(text: str, ctx=None) -> str | None:
    ctx = ctx or context()
    return classify(read_query(text, text, "", ctx), ctx)


@pytest.mark.parametrize("type_id", list(QUESTIONS))
def test_one_invented_question_per_type_gets_its_type(type_id):
    assert typed(QUESTIONS[type_id]) == MERGED[type_id]


def test_classify_returns_only_the_nine_merged_ids():
    assert set(MERGED) == set(type_words()["types"]) and len(set(MERGED.values())) == 9
    assert {typed(text) for text in QUESTIONS.values()} == set(MERGED.values())


@pytest.mark.parametrize("type_id", list(QUESTIONS))
def test_the_member_is_found_by_the_same_scores(type_id):
    ctx = context()
    q = read_query(QUESTIONS[type_id], QUESTIONS[type_id], "", ctx)
    members = [m for m, merged in MERGED.items() if merged == MERGED[type_id]]
    assert best_member(q, ctx, members) == type_id


def test_every_type_of_the_toml_has_a_question_and_the_other_way_round():
    assert set(QUESTIONS) == set(type_words()["types"]) and len(QUESTIONS) == 19


@pytest.mark.parametrize("text", OFF_TOPIC)
def test_an_off_topic_question_has_no_type(text):
    assert typed(text) is None


def test_the_result_is_deterministic_and_the_scores_follow_the_file_order():
    ctx = context()
    q = read_query(QUESTIONS["period"], "", "", ctx)
    assert scores(q, ctx) == scores(q, ctx) and list(scores(q, ctx)) == list(type_words()["types"])


def test_a_best_score_under_the_threshold_gives_none(monkeypatch):
    ctx = context()
    q = read_query(QUESTIONS["identity"], "", "", ctx)
    assert classify(q, ctx) == "consistency"
    best = max(scores(q, ctx).values())
    monkeypatch.setitem(type_words()["classify"], "threshold", best + 0.1)
    assert classify(q, ctx) is None
    monkeypatch.setitem(type_words()["classify"], "threshold", best)
    assert classify(q, ctx) == "consistency"


def test_a_lead_under_the_margin_gives_none(monkeypatch):
    ctx = context()
    q = read_query(QUESTIONS["month_max"], "", "", ctx)
    ranked = sorted(scores(q, ctx).values(), reverse=True)
    lead = ranked[0] - ranked[1]
    monkeypatch.setitem(type_words()["classify"], "margin", lead + 0.1)
    assert classify(q, ctx) is None
    monkeypatch.setitem(type_words()["classify"], "margin", lead)
    assert classify(q, ctx) == "totals"


def test_an_equation_and_a_named_running_column_are_entities():
    assert typed("Is c = a + b true?") == "consistency"
    assert typed("Does seq count the records?") == "record_lookup"


def test_a_named_date_decides_between_the_grid_of_a_date_and_the_whole_grid():
    assert typed("Which intervals are missing on 3 February 2025?") == "date_grid"
    assert typed("Which intervals are missing anywhere in the whole grid?") == "coverage"


def test_the_running_columns_and_the_sub_key_words_come_from_the_tables():
    ctx = context()
    assert running_columns(ctx) == {"seq"} and running_columns(ctx) is running_columns(ctx)
    assert "bin" in subkey_words(ctx) and "interval" in subkey_words(ctx)
    assert running_columns(context(())) == {"seq"} and "interval" not in subkey_words(context(()))


def test_dates_taken_from_the_rest_of_the_question_do_not_type_an_off_topic_part():
    ctx = context()
    whole = "On 4 February 2025, which intervals are missing? Who composed the national anthem?"
    q = read_query("Who composed the national anthem?", whole, "", ctx)
    assert q.dates and classify(q, ctx) is None


def shop_typed(part: str, question: str | None = None, context: str = "") -> str | None:
    ctx = shop_context()
    return classify(read_query(part, question or part, context, ctx), ctx)


def shop_member(part: str) -> str | None:
    """The scored type (the member) that wins, before the merge."""
    ctx = shop_context()
    return classify_member(read_query(part, part, "", ctx), ctx)


def test_years_that_come_only_from_the_context_make_no_growth_type():
    context = "The 2029 and 2030 notes use other units."
    assert shop_typed("What is the stored walkins of the first traffic record in the original unit?", context=context) \
        == "doc_conversion"
    assert shop_typed("Look at the traffic.", context=context) is None


def test_two_years_in_the_part_are_not_proof_without_a_keyword():
    ctx = shop_context()
    q = read_query("In 2029 and 2030?", "x", "", ctx)
    assert len(q.years) == 2 and scores(q, ctx)["group_total_change"] == 0.0
    assert shop_member("What is the percentage change in walkins between 2029 and 2030?") == "group_total_change"


def test_a_strong_entity_of_its_own_still_types_a_part_without_a_keyword():
    assert shop_member("sky class 3 and windforce 2") == "conditional_stats"
    assert shop_typed("Is c = a + b?") == "consistency"


def test_a_row_position_or_a_column_value_pair_weighs_for_a_conversion_not_for_a_percentage():
    assert shop_typed("What percentage does the first traffic record show for walkins?") == "doc_conversion"
    assert shop_typed("What percentage of the days have source=door?") == "doc_conversion"
    ctx = shop_context()
    pair = read_query("Look at source=door.", "x", "", ctx)
    plain = read_query("Look at source door.", "x", "", ctx)
    assert scores(pair, ctx)["doc_conversion"] > scores(plain, ctx)["doc_conversion"] == 0.0
    equation = read_query("Does total = walkins + online hold?", "x", "", ctx)
    assert scores(equation, ctx)["doc_conversion"] == 0.0


def test_denominator_words_beat_the_mean_by_flag_types():
    part = ("Compute the mean of walkins in both ways for the work flag days: treat the missing days as zero, and "
            "give both averages with every date in the denominator.")
    assert shop_member(part) == "two_denominators"


def test_a_read_code_points_to_conditional_stats_and_not_to_a_flag_mean():
    assert shop_member("What is the mean of walkins on days with sky class 3, split by flag?") == "conditional_stats"
    assert shop_member("What is the mean of walkins per work flag where sky class is 3?") == "conditional_stats"


def test_general_words_of_a_documents_only_part():
    assert shop_typed("Do the notes prove it or merely infer it?") == "docs_only"
    assert shop_typed("Prove it from the evidence, please.") == "docs_only"
    assert shop_typed("Can the notes establish a conclusion, and what are their limits?") == "docs_only"
    assert shop_typed("We still need the legend before we can explain this.") == "docs_only"


def test_a_named_date_and_a_flag_weigh_for_the_row_flags_not_for_the_group_means():
    assert shop_member("Does 3 March 2026 count as a day when staff worked a shift?") == "row_flags"
    assert shop_member("Is 4 March 2026 a work flag day?") == "row_flags"
    assert shop_member("For each work flag value, which hour has the mean walkins?") == "mean_by_flag"
    assert shop_member("For each work flag value, which hour has the highest mean walkins?") == "argmax_group_mean_by_flag"


def test_a_part_that_names_nothing_new_takes_the_type_of_the_previous_part():
    ctx = shop_context()
    first = read_query("Compute the mean of walkins both ways for the work flag days: missing days as zero, and with "
                       "every date in the denominator.", "x", "", ctx)
    assert classify(first, ctx) == "group_stats"
    previous = (first, "group_stats")
    same = read_query("Which of the two is larger?", "x", "", ctx)
    assert classify(same, ctx) is None and classify(same, ctx, previous) == "group_stats"
    new_column = read_query("Which of the two is larger for online?", "x", "", ctx)
    assert classify(new_column, ctx, previous) is None
    assert classify(same, ctx, (first, None)) is None
    own = read_query("Does total = walkins + online hold?", "x", "", ctx)
    assert classify(own, ctx, previous) == "consistency"


def test_words_of_padding_with_zeros_weigh_for_the_padded_mean():
    assert shop_member("Insert zeros and divide by all of them.") == "mean_vs_padded"
    assert shop_member("If we insert zeros and divide, what do we get for walkins?") == "mean_vs_padded"


def test_a_code_on_the_column_of_the_measure_is_no_conditional_statistic():
    assert shop_member("What is the mean of sky class on days with sky class 3?") != "conditional_stats"
    assert shop_member("What is the mean of walkins on days with sky class 3?") == "conditional_stats"


def test_legend_and_label_words_with_a_code_point_to_the_documents():
    assert shop_typed("What does the text call sky class 3, and which name does it give that code?") == "docs_only"
    assert shop_typed("The legend says sky class 3 is cloudy; elsewhere it is labelled overcast.") == "docs_only"
    assert shop_typed("In the notes sky class 3 means cloudy and also overcast, so what are the names?") == "docs_only"


def test_a_read_code_without_a_date_or_a_label_is_a_condition_and_not_a_padded_mean():
    part = "What is the mean of walkins on days with sky class 3, missing days counted as zero and divided by all days?"
    ctx = shop_context()
    q = read_query(part, part, "", ctx)
    assert q.codes and not q.dates and not q.labels
    assert scores(q, ctx)["mean_vs_padded"] == 0.0
    assert shop_member(part) == "conditional_stats"
    dated = "What is the mean of walkins on 3 March 2026 if all hours are padded with zero?"
    assert shop_member(dated) == "mean_vs_padded"
