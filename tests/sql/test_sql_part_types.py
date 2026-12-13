"""Review 1 of phases 2-3: each part's own answer type, when the program's parts gave it, shows on its line of the
Understanding block, and D4 compiles each part of an independent multi-part answer with that type; without one,
everything stays as it was. Invented readings only."""

from genai_skopje.answering.understanding import Part, Understanding
from genai_skopje.sql import plan_sql
from genai_skopje.sql.binding import render_understanding

TYPED = Understanding((Part("COUNT", "permits", "permit", answer_type="count"),
                       Part("SHARE", "schools", "permit", answer_type="percentage")), "count", 1)


def test_each_part_line_shows_its_own_answer_type() -> None:
    block = render_understanding(TYPED, ())

    assert "(1) COUNT of permits (permit) -> count" in block
    assert "(2) SHARE of schools (permit) -> percentage" in block


def test_guard_a_part_without_a_type_of_its_own_keeps_its_line() -> None:
    # Guard test: with the switch off no part has a type, and the block is that of the base.
    block = render_understanding(Understanding((Part("COUNT", "permits", "permit"),), "count"), ())

    assert "(1) COUNT of permits (permit)\n" in block and "->" not in block


def test_d4_compiles_each_independent_part_with_its_own_type(monkeypatch) -> None:
    seen: list[str] = []

    def branch(part, bindings, session, shape, lexicon, cfg, *, preferred_answer_type: str = "decimal"):
        seen.append(preferred_answer_type)
        return None, "", "stop"

    monkeypatch.setattr(plan_sql, "_compile_scalar_branch_sql", branch)
    reading = Understanding((Part("SHARE", "schools", "permit", answer_type="percentage"),
                             Part("COUNT", "permits", "permit", answer_type="count")), "count")

    plan_sql._compile_multi_part(reading, {1: (), 2: ()}, None, None, None, None)

    assert seen == ["percentage"]


def test_guard_d4_takes_the_reading_s_type_for_a_part_without_one(monkeypatch) -> None:
    # Guard test: without the program's parts, D4 is as before.
    seen: list[str] = []

    def branch(part, bindings, session, shape, lexicon, cfg, *, preferred_answer_type: str = "decimal"):
        seen.append(preferred_answer_type)
        return None, "", "stop"

    monkeypatch.setattr(plan_sql, "_compile_scalar_branch_sql", branch)
    reading = Understanding((Part("SHARE", "schools", "permit"), Part("COUNT", "permits", "permit")), "count")

    plan_sql._compile_multi_part(reading, {1: (), 2: ()}, None, None, None, None)

    assert seen == ["count"]
