"""CTDD unit tests for Round 009: deterministic multi-part decomposition, Context conventions,
convention application on SQL results, per-part answer composition with per-part evidence,
explicit unanswerable handling, Yes/No + reason formatting, and per-part budget splitting.

Every test follows strict 1-behavior = 1-test with separate guard tests.
"""

from __future__ import annotations

from genai_skopje.locators import Row
from genai_skopje.sql.engine import ProvenanceItem, SqlResult
from genai_skopje.sql.multipart import (
    ContextConventions,
    PartAnswer,
    PartBudget,
    QuestionPart,
    allocate_part_budgets,
    apply_conventions_to_sql_result,
    compose_multipart_answer,
    convert_numeric_unit,
    decompose_question,
    extract_context_conventions,
    format_convention_number,
)


# --- Step 1: Deterministic question decomposition ---

def test_r009_step1_decompose_value_and_comparison_english() -> None:
    parts = decompose_question("What is the total park area in ha and how does it compare with 2022?")
    assert len(parts) == 2
    assert parts[0].kind == "number" and parts[0].unit == "ha"
    assert parts[1].index == 2 and "compare" in parts[1].text.lower()


def test_r009_step1_decompose_count_and_largest_member() -> None:
    parts = decompose_question("How many trees are recorded, and which district has the largest count?")
    assert len(parts) == 2
    assert parts[0].kind == "number"
    assert parts[1].kind == "name"


def test_r009_step1_decompose_yes_no_and_reason_english_and_macedonian() -> None:
    en = decompose_question("Does the 2024 total exceed 500 MWh, and why?")
    assert len(en) == 2
    assert en[0].kind == "yes_no" and not en[0].is_reason
    assert en[1].is_reason is True

    mk = decompose_question("Дали вкупната површина надминува 100 ha и зошто?")
    assert len(mk) == 2
    assert mk[0].kind == "yes_no" and not mk[0].is_reason
    assert mk[1].is_reason is True


def test_r009_step1_decompose_multiple_sentences_and_enumerated_parts() -> None:
    parts = decompose_question(
        "1) Calculate the average bus headway in minutes. 2) Name the route with the highest frequency. "
        "3) When was the latest schedule update?"
    )
    assert len(parts) == 3
    assert parts[0].kind == "number" and parts[0].unit == "min"
    assert parts[1].kind == "name"
    assert parts[2].kind == "date"


def test_r009_step1_guard_single_coordinated_noun_phrase_not_over_split() -> None:
    parts = decompose_question("How many parks and gardens are listed in the municipal inventory?")
    assert len(parts) == 1
    assert parts[0].kind == "number"


def test_r009_step1_guard_max_parts_cap_respected() -> None:
    parts = decompose_question(
        "1) Count A. 2) Count B. 3) Count C. 4) Count D. 5) Count E.",
        max_parts=3,
    )
    assert len(parts) == 3
    assert [p.index for p in parts] == [1, 2, 3]


# --- Step 2: Deterministic Context conventions extraction ---

def test_r009_step2_extract_decimals_and_rounding_mode() -> None:
    c1 = extract_context_conventions("Round all numeric answers to 2 decimal places using half-up rounding.")
    assert c1.decimals == 2 and c1.rounding_mode == "half_up"

    c2 = extract_context_conventions("Report to the nearest integer (banker's rounding / round half to even).")
    assert c2.decimals == 0 and c2.rounding_mode == "half_even"

    c3 = extract_context_conventions("Заокружи на 1 децимала надолу.")
    assert c3.decimals == 1 and c3.rounding_mode == "floor"


def test_r009_step2_extract_unit_date_range_timezone_edition_and_count_mode() -> None:
    ctx = (
        "Express area in hectares (ha). Filter records from 2023-01-01 to 2023-12-31 (UTC+1). "
        "Use sheet 'Summary_2023' and count distinct entities rather than rows."
    )
    conv = extract_context_conventions(ctx)
    assert conv.unit == "ha"
    assert conv.date_start == "2023-01-01" and conv.date_end == "2023-12-31"
    assert conv.timezone == "UTC+1"
    assert "Summary_2023" in conv.edition_or_sheet
    assert conv.count_mode == "distinct"


def test_r009_step2_extract_macedonian_conventions_and_records_mode() -> None:
    ctx = "Изрази во km², за периодот 2022-01-01 до 2022-06-30, издание 2023, број ги сите записи."
    conv = extract_context_conventions(ctx)
    assert conv.unit == "km²"
    assert conv.date_start == "2022-01-01" and conv.date_end == "2022-06-30"
    assert "2023" in conv.edition_or_sheet
    assert conv.count_mode == "records"


def test_r009_step2_guard_empty_context_gives_empty_conventions() -> None:
    conv = extract_context_conventions("")
    assert conv == ContextConventions()
    assert not conv.has_any()


# --- Step 3: Applying conventions in code on SQL results ---

def test_r009_step3_convert_numeric_unit_exact_si_scales() -> None:
    assert convert_numeric_unit(25000.0, "m²", "ha") == 2.5
    assert convert_numeric_unit(1500.0, "m", "km") == 1.5
    assert convert_numeric_unit(2500.0, "kWh", "MWh") == 2.5
    assert convert_numeric_unit(0.125, "ratio", "%") == 12.5
    assert convert_numeric_unit(10.0, "m²", "km") is None  # incompatible dimensions -> never guesses


def test_r009_step3_format_convention_number_respects_decimals_rounding_and_unit() -> None:
    assert format_convention_number(12.345, decimals=2, rounding_mode="half_up", unit="ha") == "12.35 ha"
    assert format_convention_number(12.345, decimals=2, rounding_mode="half_even", unit="ha") == "12.34 ha"
    assert format_convention_number(12.349, decimals=2, rounding_mode="floor", unit="%") == "12.34%"
    assert format_convention_number(12.341, decimals=2, rounding_mode="ceil", unit="km") == "12.35 km"
    assert format_convention_number(-0.0001, decimals=2, rounding_mode="half_up", unit="m") == "0.00 m"


def test_r009_step3_apply_conventions_to_sql_result_converts_and_rounds_in_code() -> None:
    res = SqlResult(ok=True, columns=("district", "geom_area_m2"), rows=(("Centar", 25432.0), ("Karpos", 10150.0)))
    conv = ContextConventions(decimals=2, rounding_mode="half_up", unit="ha")
    applied, note = apply_conventions_to_sql_result(res, conv, col_units={"geom_area_m2": "m²"})
    assert applied.ok and applied.rows == (("Centar", "2.54 ha"), ("Karpos", "1.02 ha"))
    assert "ha" in note and "2" in note


def test_r009_step3_guard_non_numeric_and_id_columns_not_converted_or_rounded() -> None:
    res = SqlResult(ok=True, columns=("_row", "entity_id", "year", "name"), rows=((1, 42, 2024, "Oak"),))
    conv = ContextConventions(decimals=2, rounding_mode="half_up", unit="ha")
    applied, note = apply_conventions_to_sql_result(res, conv, col_units={})
    assert applied.rows == ((1, 42, 2024, "Oak"),)
    assert note == ""


# --- Steps 4, 5, 6: Composing per-part answers, per-part evidence, unanswerable, Yes/No + reason ---

def test_r009_step4_compose_multipart_answer_orders_parts_and_preserves_per_part_evidence() -> None:
    parts = (
        QuestionPart(1, "What is the total count?", "number"),
        QuestionPart(2, "Which park is largest?", "name"),
    )
    ev1 = (ProvenanceItem("S1", Row(1), "total=205"),)
    ev2 = (ProvenanceItem("S2", Row(4), "park=Central, area=12.5 ha"),)
    ans_text, ordered_ev = compose_multipart_answer(
        parts,
        [
            PartAnswer(2, "answered", "Central is the largest park (12.5 ha).", provenance=ev2),
            PartAnswer(1, "answered", "The total count is 205.", provenance=ev1),
        ],
        question="What is the total count and which park is largest?",
    )
    assert ans_text.index("205") < ans_text.index("Central")
    assert ordered_ev == (ev1[0], ev2[0])


def test_r009_step5_unanswerable_and_missing_parts_stated_explicitly_never_omitted() -> None:
    parts_en = (
        QuestionPart(1, "How many parks are listed?", "number"),
        QuestionPart(2, "What is the annual maintenance budget?", "number"),
    )
    text_en, _ = compose_multipart_answer(
        parts_en,
        [
            PartAnswer(1, "answered", "There are 14 parks listed."),
            PartAnswer(2, "unanswerable", "", reason="no budget column in sources"),
        ],
        question="How many parks are listed and what is the annual maintenance budget?",
    )
    assert "14 parks" in text_en
    assert "cannot be determined from the provided sources" in text_en.lower()
    assert "no budget column in sources" in text_en

    parts_mk = (
        QuestionPart(1, "Колку паркови има?", "number"),
        QuestionPart(2, "Колку е буџетот?", "number"),
    )
    text_mk, _ = compose_multipart_answer(
        parts_mk,
        [PartAnswer(1, "answered", "Има 14 паркови.")],  # Part 2 omitted!
        question="Колку паркови има и колку е буџетот?",
    )
    assert "Има 14 паркови" in text_mk
    assert "не може да се утврди од дадените извори" in text_mk.lower()


def test_r009_step6_yes_no_starts_with_yes_or_no_followed_by_separate_reason_with_evidence() -> None:
    parts = (
        QuestionPart(1, "Does total exceed 500 MWh?", "yes_no", is_reason=False),
        QuestionPart(2, "Why?", "text", is_reason=True),
    )
    ev1 = (ProvenanceItem("S1", Row(1), "total_mwh=620"),)
    ev2 = (ProvenanceItem("S1", Row(2), "district_heating=410"),)
    text, ev = compose_multipart_answer(
        parts,
        [
            PartAnswer(1, "answered", "Yes, the total is 620 MWh.", provenance=ev1),
            PartAnswer(2, "answered", "District heating alone contributes 410 MWh.", provenance=ev2),
        ],
        question="Does total exceed 500 MWh and why?",
    )
    assert text.startswith("Yes.")
    assert "District heating alone contributes 410 MWh" in text
    assert ev == (ev1[0], ev2[0])

    text_no, _ = compose_multipart_answer(
        parts,
        [
            PartAnswer(1, "answered", "No, the total is only 310 MWh.", provenance=ev1),
            PartAnswer(2, "answered", "Two plants were offline in Q4.", provenance=ev2),
        ],
        question="Does total exceed 500 MWh and why?",
    )
    assert text_no.startswith("No.")
    assert "Two plants were offline in Q4" in text_no


# --- Step 7: Deterministic budget split across parts ---

def test_r009_step7_allocate_part_budgets_splits_calls_and_tokens_within_caps() -> None:
    alloc = allocate_part_budgets(
        available_calls=7,
        available_tokens=6000,
        n_parts=3,
        min_calls_per_part=1,
        max_calls_per_part=3,
        synthesis_calls=1,
    )
    assert len(alloc) == 3
    assert all(isinstance(b, PartBudget) for b in alloc)
    assert sum(b.calls for b in alloc) <= 6  # reserves 1 synthesis call
    assert sum(b.tokens for b in alloc) <= 6000
    assert all(b.calls >= 1 and b.tokens > 0 for b in alloc)


def test_r009_step7_guard_tight_budget_marks_overflow_parts_zero_calls() -> None:
    alloc = allocate_part_budgets(
        available_calls=2,
        available_tokens=2000,
        n_parts=3,
        min_calls_per_part=1,
        max_calls_per_part=3,
        synthesis_calls=1,
    )
    assert len(alloc) == 3
    assert alloc[0].calls == 1
    assert alloc[1].calls == 0 and alloc[2].calls == 0


def test_r009_multipart_edge_cases_and_guards() -> None:
    from genai_skopje.sql.multipart import (
        _ensure_terminal_punct,
        _normalize_yes_no_text,
        _split_clause_conjunctions,
        normalize_unit,
    )

    # Empty / trivial inputs and all ContextConventions formatting branches
    assert normalize_unit("   ") == ""
    assert decompose_question("   ") == ()
    assert _split_clause_conjunctions("   ") == []
    assert _ensure_terminal_punct("   ") == ""
    assert _normalize_yes_no_text("   ") == ""
    assert _normalize_yes_no_text("The value exceeds 10") == "The value exceeds 10."
    assert _normalize_yes_no_text("Yes") == "Yes." and _normalize_yes_no_text("No") == "No."

    c_tenth = extract_context_conventions("Round up to the nearest tenth.")
    assert c_tenth.decimals == 1 and c_tenth.rounding_mode == "ceil"
    c_hund = extract_context_conventions("Round to the nearest hundredth.")
    assert c_hund.decimals == 2
    full_conv = ContextConventions(2, "half_up", "ha", "2023-01-01", "2023-12-31", "UTC", "2023", "distinct")
    summ = full_conv.format_summary()
    assert "rounding=2" in summ and "unit=ha" in summ and "period=2023-01-01..2023-12-31" in summ
    assert "timezone=UTC" in summ and "edition/sheet=2023" in summ and "count_mode=distinct" in summ
    assert ContextConventions().format_summary() == ""

    # Generic fallback text part + numbered list with blank trailing segment
    p_txt = decompose_question("Describe the methodology used.")
    assert len(p_txt) == 1 and p_txt[0].kind == "text"
    p_enum = decompose_question("1) First check. 2)   ")
    assert len(p_enum) == 1

    # Unit conversion & number formatting edge cases
    assert convert_numeric_unit(5.0, "", "ha") is None
    assert convert_numeric_unit(5.0, "ha", "ha") == 5.0
    assert format_convention_number(float("nan"), decimals=2) == "nan"
    assert format_convention_number(42, decimals=None) == "42"
    assert format_convention_number(1e35, decimals=2) == str(1e35)

    # apply_conventions_to_sql_result edge cases (failed, float rounding without unit, incompatible unit)
    err_res = SqlResult(False, error_code="syntax", error_message="bad")
    assert apply_conventions_to_sql_result(err_res, full_conv)[0] == err_res
    flt_res = SqlResult(True, columns=("avg_score",), rows=((3.14159,),))
    flt_app, flt_note = apply_conventions_to_sql_result(flt_res, ContextConventions(decimals=2))
    assert flt_app.rows == (("3.14",),) and "avg_score" in flt_note
    incompat_res = SqlResult(True, columns=("geom_length_m",), rows=((100,),))
    assert apply_conventions_to_sql_result(incompat_res, ContextConventions(unit="ha"))[1] == ""
    same_u_res = SqlResult(True, columns=("geom_area_m2",), rows=((50,),))
    assert apply_conventions_to_sql_result(same_u_res, ContextConventions(unit="m²"))[1] == ""

    # Deduplicating identical provenance across parts + budget edge cases (n_parts=0, surplus calls)
    ev = ProvenanceItem("S1", Row(1), "v=1")
    parts2 = (QuestionPart(1, "Part A?", "number"), QuestionPart(2, "Part B?", "text"))
    _, dedup_ev = compose_multipart_answer(
        parts2,
        [PartAnswer(1, "answered", "A is 1", provenance=(ev,)), PartAnswer(2, "answered", "B is ok", provenance=(ev,))],
    )
    assert dedup_ev == (ev,)
    assert allocate_part_budgets(5, 1000, 0) == ()
    surplus = allocate_part_budgets(10, 4000, 2, min_calls_per_part=1, max_calls_per_part=2, synthesis_calls=1)
    assert [b.calls for b in surplus] == [2, 2] and sum(b.tokens for b in surplus) == 4000


# --- Round 016: general fixes for 009 over-splitting, false units, and concise composition ---

def test_r016_009_decompose_ignores_declarative_premises_and_method_constraints() -> None:
    p1 = decompose_question(
        "Tuesday 8 December is a public holiday. Does bus 13A run the same number of trips as on Sunday?"
    )
    assert len(p1) == 1 and p1[0].kind == "yes_no"

    p2 = decompose_question(
        "For a budget estimate, give the area of zone 1912/A1 in hectares, rounded to two decimal places. "
        "Use its actual published geometry, calculate in metres, and do not repair or replace the boundary."
    )
    assert len(p2) == 1 and p2[0].kind == "number" and p2[0].unit == "ha"

    p3 = decompose_question(
        "I'm checking order 453 in the attached register. What was its confirmed date?"
    )
    assert len(p3) == 1 and p3[0].text == "What was its confirmed date?"


def test_r016_009_decompose_does_not_split_compound_predicates_or_elaboration_tails() -> None:
    assert len(decompose_question(
        "Park A lists different opening hours by month and is closed from November to February. "
        "Assuming those hours apply every day, how many opening hours does it offer in 2027?"
    )) == 1
    assert len(decompose_question(
        "Using the report's 2019 total freight volume and the share of it moved by road, "
        "estimate road freight transport in 2019 in billion tonne-km."
    )) == 1
    assert len(decompose_question(
        "Which district has the largest listed area, and what is that area?"
    )) == 1
    p_yn = decompose_question(
        "Is the share higher for group A than group B? Give both shares."
    )
    assert len(p_yn) == 1 and p_yn[0].kind == "yes_no"


def test_r016_009_extract_context_conventions_requires_reporting_directive_for_unit() -> None:
    c_false = extract_context_conventions(
        "created_at is written as MM/DD/YYYY. Use the Voltage column (minute-average volts). "
        "FLAECHE is written as text in square metres. The energy of one minute is kW x 1/60 h, in kWh."
    )
    assert c_false.unit == ""

    c_pct = extract_context_conventions(
        "Use Table 5.1, table of electricity generated (TWh), comparing Q2 2026 with Q2 2025; "
        "report the percentage to 2 decimal places."
    )
    assert c_pct.unit == "%" and c_pct.decimals == 2

    c_dir = extract_context_conventions("Express area in hectares (ha) and round to 2 decimal places.")
    assert c_dir.unit == "ha" and c_dir.decimals == 2


def test_r016_009_compose_multipart_answer_truncates_long_unanswerable_clause_preserving_numbers() -> None:
    long_q = "What is the annual maintenance cost " + ("with detailed breakdown " * 12) + "for all zones?"
    parts = (
        QuestionPart(1, long_q, "number"),
        QuestionPart(2, "What is the total area?", "number", "ha"),
    )
    text, _ = compose_multipart_answer(
        parts,
        [
            PartAnswer(1, "unanswerable", "", "no cost column"),
            PartAnswer(2, "answered", "The total area is 412.50 ha."),
        ],
        question="1) cost 2) area",
    )
    assert "412.50 ha" in text
    assert len(text) < 260


def test_r016_009_classify_ignores_verb_mean_and_extracts_how_many_unit() -> None:
    p_mean = decompose_question(
        "The column shows '(+)' for hydro in Q2. What does that mean, and what is the actual change?",
        "Report the percentage to two decimals.",
    )
    assert len(p_mean) == 2
    assert p_mean[0].kind == "text" and p_mean[0].unit == ""
    assert p_mean[1].kind == "number" and p_mean[1].unit == "%"

    p_min = decompose_question(
        "Is Park A open longer in summer than winter? By how many minutes does summer opening differ from winter?",
        "Report areas in whole square metres.",
    )
    assert len(p_min) == 2
    assert p_min[0].kind == "yes_no"
    assert p_min[1].kind == "number" and p_min[1].unit == "min"

    p_pp = decompose_question("How many percentage points higher was City A than City B?")
    assert len(p_pp) == 1 and p_pp[0].kind == "number" and p_pp[0].unit == "%"


def test_r016_009_guard_multipart_clause_edge_branches() -> None:
    from genai_skopje.sql.multipart import _is_elaboration_tail, _is_request_clause, _split_clause_conjunctions

    assert _is_request_clause("") is False
    assert _is_request_clause("For the briefing, data are published yearly.") is False
    assert _is_elaboration_tail("") is False
    assert _is_elaboration_tail("Give the total in GWh.") is False
    assert _split_clause_conjunctions(", and what is the count?") == ["and what is the count?"]
    assert _split_clause_conjunctions("Count parks and ") == ["Count parks and"]
    # Enumerated empty segment + semicolon empty segment
    assert len(decompose_question("1)  2) How many parks?")) == 1
    assert len(decompose_question("What is the total?; ")) == 1
