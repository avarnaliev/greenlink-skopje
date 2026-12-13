"""Deterministic P6 assembly into `Understanding` and integration with `correct_understanding` (D1-P, 27.11.2026).

Covers single-part and multi-part (`SHARE`, `CHANGE`, `COMPARE`) assembly, `iso_period`, `open_end` bounds,
backwards bounds, `verbatim_text` preservation (`period_unread`), hallucinated-decimals suppression, and `p5=None`.
Synthetic inputs only.
"""

import pytest

from genai_skopje.answering.lexicon import load_lexicon
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.subphases_assemble import assemble_and_correct, assemble_p6
from genai_skopje.answering.subphases_extract import P1Facts, P2Facts, extract_p1, extract_p2
from genai_skopje.answering.subphases_parse import (
    P3Part,
    P3Reading,
    P4Filter,
    P4PartOp,
    P4Reading,
    P5Period,
    P5Reading,
)
from genai_skopje.answering.understanding import EXCLUDE, INCLUDE, Compare, Filter, Part, Period, Understanding

LEXICON = load_lexicon()


def test_single_part_with_readable_period_normalizes_to_iso_and_marks_unmatched_decimals() -> None:
    q = "How many permits were issued in Centar in February 2008?"
    p1 = extract_p1(q, "", LEXICON)
    p2 = extract_p2(q, "", LEXICON)
    # Model gave decimals=2 with no literal rounding rule in question or Context: P6 preserves 2 and marks it.
    p3 = P3Reading((P3Part("permits", "permit", "permits.csv", "permits"),), "count", decimals=2)
    p4 = P4Reading((P4PartOp(1, "COUNT", (), filters=(P4Filter("district", "Centar", INCLUDE, "="),)),))
    p5 = P5Reading(True, (P5Period(1, "issued date", "February 2008", "February 2008", INCLUDE, "="),))

    raw, corrected, marks = assemble_and_correct(p1, p2, p3, p4, p5, q, LEXICON)

    assert raw.decimals == 2
    assert raw.parts[0].filters[1].period == Period("February 2008", "February 2008")
    assert corrected == Understanding(
        parts=(
            Part(
                op="COUNT",
                measure="permits",
                entity="permit",
                source="permits.csv",
                table="permits",
                filters=(
                    Filter("district", "Centar", None, INCLUDE, "="),
                    Filter("issued date", "", Period("2008-02-01", "2008-02-29"), INCLUDE, "="),
                ),
            ),
        ),
        answer_type="count",
        decimals=2,
    )
    assert marks == ("decimals_unmatched", "period_iso")


def test_multipart_share_change_compare_and_verbatim_or_open_end_periods() -> None:
    q = (
        "How much did metropolitan share change in the year ending March 2020, and is it above the bound "
        "from 2020-01-01 to today?"
    )
    ctx = "Report percentages to two decimal places."
    p1 = extract_p1(q, ctx, LEXICON)
    p2 = extract_p2(q, ctx, LEXICON)
    p3 = P3Reading(
        parts=(
            P3Part("metropolitan share", "group"),
            P3Part("share change", "group"),
            P3Part("whether share exceeds bound", "comparison"),
        ),
        answer_type="yes_no",
        decimals=2,
    )
    p4 = P4Reading((
        P4PartOp(1, "SHARE", (), part="metropolitan", whole="all groups",
                 filters=(P4Filter("group", "non-metropolitan", EXCLUDE, "="),)),
        P4PartOp(2, "CHANGE", (1,), old="2019", new="2020"),
        P4PartOp(3, "COMPARE", (), compare=Compare("(1)", ">", "(2)")),
    ))
    p5 = P5Reading(
        True,
        (
            P5Period(
                1, "fiscal year",
                "in the year ending March 2020", "in the year ending March 2020", INCLUDE, "=",
            ),
            P5Period(2, "effective date", "2020", "present", INCLUDE, ">="),
            P5Period(3, "span", "2019", "2015", INCLUDE, ">="),
        ),
    )

    raw, corrected, marks = assemble_and_correct(p1, p2, p3, p4, p5, q, LEXICON)

    assert raw.decimals == 2 and corrected.decimals == 2
    # Part 1 verbatim_text stays untouched as written with period_unread.
    assert corrected.parts[0].filters[1].period == Period(
        "in the year ending March 2020", "in the year ending March 2020",
    )
    # Part 2 open_end ("today") becomes an exact lower bound via 36f7e03's period_bound rule.
    assert corrected.parts[1].filters == (Filter("effective date", "2020-01-01", None, INCLUDE, ">="),)
    # Part 3 backwards bound ("2019" to "2015") stays whole as written, and depends_added adds (1, 2).
    assert corrected.parts[2].filters == (Filter("span", "", Period("2019", "2015"), INCLUDE, ">="),)
    assert corrected.parts[2].depends_on == (1, 2)
    assert set(marks) == {"period_unread", "period_bound", "depends_added"}


def test_p6_never_overwrites_or_deletes_model_decimals_and_marks_unmatched_cases() -> None:
    q = "How many parks are there?"
    p2 = P2Facts((), ())
    p4 = P4Reading((P4PartOp(1, "COUNT", ()),))

    # 1. Single rule in Context ("Round percentages to 2 decimal places.") + model gives count, decimals=0.
    p1_single = extract_p1(q, "Round percentages to 2 decimal places.", LEXICON)
    assert p1_single.context_decimals == (2,)
    raw_1, corr_1, marks_1 = assemble_and_correct(
        p1_single, p2, P3Reading((P3Part("parks", "park"),), "count", decimals=0), p4, None, q, LEXICON,
    )
    assert raw_1.decimals == 0 and corr_1.decimals == 0
    assert marks_1 == ("decimals_unmatched",)

    # Matching that single rule produces no mark.
    _, corr_1_ok, marks_1_ok = assemble_and_correct(
        p1_single, p2, P3Reading((P3Part("parks", "park"),), "percentage", decimals=2), p4, None, q, LEXICON,
    )
    assert corr_1_ok.decimals == 2 and marks_1_ok == ()

    # 2. Two rules (in Context or split across question and Context): matched values have no mark; unmatched is kept
    # and marked.
    p1_two_ctx = P1Facts((), (), (), (), question_decimals=(), context_decimals=(0, 2))
    for matched_dec in (0, 2):
        _, corr_ok, marks_ok = assemble_and_correct(
            p1_two_ctx, p2, P3Reading((P3Part("m", "e"),), "decimal", decimals=matched_dec), p4, None, q, LEXICON,
        )
        assert corr_ok.decimals == matched_dec and marks_ok == ()
    _, corr_two_unm, marks_two_unm = assemble_and_correct(
        p1_two_ctx, p2, P3Reading((P3Part("m", "e"),), "decimal", decimals=5), p4, None, q, LEXICON,
    )
    assert corr_two_unm.decimals == 5 and marks_two_unm == ("decimals_unmatched",)

    p1_split = P1Facts((), (), (), (), question_decimals=(6,), context_decimals=(2,))
    _, corr_q6, marks_q6 = assemble_and_correct(
        p1_split, p2, P3Reading((P3Part("m", "e"),), "decimal", decimals=6), p4, None, q, LEXICON,
    )
    assert corr_q6.decimals == 6 and marks_q6 == ()
    _, corr_c2, marks_c2 = assemble_and_correct(
        p1_split, p2, P3Reading((P3Part("m", "e"),), "decimal", decimals=2), p4, None, q, LEXICON,
    )
    assert corr_c2.decimals == 2 and marks_c2 == ()
    _, corr_split_unm, marks_split_unm = assemble_and_correct(
        p1_split, p2, P3Reading((P3Part("m", "e"),), "decimal", decimals=4), p4, None, q, LEXICON,
    )
    assert corr_split_unm.decimals == 4 and marks_split_unm == ("decimals_unmatched",)

    # 3. Zero literal rules: integer decimals (including 0) are preserved verbatim and marked decimals_unmatched.
    p1_none = extract_p1(q, "", LEXICON)
    assert p1_none.question_decimals == () and p1_none.context_decimals == ()
    raw_0, corr_0, marks_0 = assemble_and_correct(
        p1_none, p2, P3Reading((P3Part("parks", "park"),), "count", decimals=0), p4, None, q, LEXICON,
    )
    assert raw_0.decimals == 0 and corr_0.decimals == 0
    assert marks_0 == ("decimals_unmatched",)

    # 4. decimals=None: preserved as None with 0, 1, or 2 literal rules, never marked decimals_unmatched.
    for p1_case in (p1_none, p1_single, p1_two_ctx, p1_split):
        raw_null, corr_null, marks_null = assemble_and_correct(
            p1_case, p2, P3Reading((P3Part("parks", "park"),), "count", decimals=None), p4, None, q, LEXICON,
        )
        assert raw_null.decimals is None and corr_null.decimals is None
        assert marks_null == ()


def test_p6_preserves_p3_and_p4_when_p5_is_none_or_false_and_rejects_mismatched_lengths() -> None:
    p1 = P1Facts((), (), (), (), (), ())
    p2 = P2Facts((), ())
    p3 = P3Reading((P3Part("count", "row"),), "count", decimals=None)
    p4 = P4Reading((P4PartOp(1, "COUNT", (), filters=(P4Filter("zone", "A", INCLUDE, "="),)),))

    assembled_none = assemble_p6(p1, p2, p3, p4, None, LEXICON)
    assembled_false = assemble_p6(p1, p2, p3, p4, P5Reading(False, ()), LEXICON)
    assert assembled_none == assembled_false
    assert assembled_none.parts[0].filters == (Filter("zone", "A", None, INCLUDE, "="),)

    with pytest.raises(OutputError) as err_count:
        assemble_p6(p1, p2, p3, P4Reading(()), None, LEXICON)
    assert err_count.value.code == "wrong_part_count"

    bad_p5 = P5Reading(True, (P5Period(2, "year", "2024", "2024", INCLUDE, "="),))
    with pytest.raises(OutputError) as err_idx:
        assemble_p6(p1, p2, p3, p4, bad_p5, LEXICON)
    assert err_idx.value.code == "bad_part_index"

    # Closed spans convert via read_period (`period_iso`); open phrases ("before 2015", "after 1 May 2021") stay
    # verbatim as written and carry `period_unread` (never `period_bound`).
    p5_mix = P5Reading(
        True,
        (
            P5Period(1, "quarter", "Q1 2025", "Q1 2025", INCLUDE, "="),
            P5Period(1, "months", "from June to August 2025", "from June to August 2025", INCLUDE, "between"),
            P5Period(1, "open_before", "before 2015", "before 2015", INCLUDE, "="),
            P5Period(1, "open_after", "after 1 May 2021", "after 1 May 2021", INCLUDE, "="),
        ),
    )
    _, corr_mix, marks_mix = assemble_and_correct(p1, p2, p3, p4, p5_mix, "How many?", LEXICON)
    assert corr_mix.parts[0].filters[1].period == Period("2025-01-01", "2025-03-31")
    assert corr_mix.parts[0].filters[2].period == Period("2025-06-01", "2025-08-31")
    assert corr_mix.parts[0].filters[3] == Filter("open_before", "", Period("before 2015", "before 2015"), INCLUDE, "=")
    assert corr_mix.parts[0].filters[4] == Filter(
        "open_after", "", Period("after 1 May 2021", "after 1 May 2021"), INCLUDE, "=",
    )
    assert marks_mix == ("period_iso", "period_unread")
    assert "period_bound" not in marks_mix

    # Separate test with only open phrases confirms `marks` is strictly `("period_unread",)`.
    p5_open_only = P5Reading(
        True,
        (
            P5Period(1, "d1", "before 2015", "before 2015", INCLUDE, "="),
            P5Period(1, "d2", "after 1 May 2021", "after 1 May 2021", INCLUDE, "="),
        ),
    )
    _, corr_open, marks_open = assemble_and_correct(p1, p2, p3, p4, p5_open_only, "How many?", LEXICON)
    assert corr_open.parts[0].filters[1].period == Period("before 2015", "before 2015")
    assert corr_open.parts[0].filters[2].period == Period("after 1 May 2021", "after 1 May 2021")
    assert marks_open == ("period_unread",)
