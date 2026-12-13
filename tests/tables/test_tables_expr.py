import pytest

from genai_skopje.tables.base import TableLimits
from genai_skopje.tables.expr import ExprError, ExprLimits, evaluate, names_in


def test_number_forms_and_precedence():
    assert evaluate("2 + 3 * 4", {}) == 14
    assert evaluate("(2 + 3) * 4", {}) == 20
    assert evaluate("10 - 4 - 3", {}) == 3
    assert evaluate("100 / 4 / 5", {}) == 5
    assert evaluate("1.5 + .5", {}) == 2
    assert evaluate("1e2 + 2.5E-1", {}) == 100.25
    assert evaluate("-3 + 5", {}) == 2
    assert evaluate("--3", {}) == 3
    assert evaluate("2 * -3", {}) == -6


def test_percentage_change_normalised_back_and_weighted_sum():
    assert evaluate("(r1 - 4) / 4 * 100", {"r1": 5}) == 25
    assert evaluate("r1 * 4", {"r1": 89.25}) == 357
    assert evaluate("r1 * 0.5 + r2 * 3", {"r1": 100, "r2": 10}) == 80
    # mean with the missing cells counted: 357 / 24
    assert evaluate("round(r1 / 24, 3)", {"r1": 357}) == 14.875


def test_functions():
    assert evaluate("abs(3 - 10)", {}) == 7
    assert evaluate("min(5, 2, 9)", {}) == 2
    assert evaluate("max(5, 2 + 9, 1)", {}) == 11
    assert evaluate("round(2.5, 0)", {}) == 3  # half up, not banker's
    assert evaluate("round(0.125, 2)", {}) == 0.13
    assert evaluate("round(-2.5, 0)", {}) == -3  # half away from zero


@pytest.mark.parametrize("expr,reason", [
    ("", "empty"),
    ("   ", "empty"),
    ("2 ** 3", "'**'"),
    ("r1.real", "'.'"),
    ("__import__", "'__'"),
    ("r1 $ 2", "'$'"),
    ("2 +", "ends too early"),
    ("(2 + 3", "expected ')'"),
    ("2 3", "unexpected"),
    ("foo(1)", "unknown function 'foo'"),
    ("abs(1, 2)", "takes 1"),
    ("min(1)", "takes 2 to 10"),
    ("round(1)", "takes 2"),
    ("round(1, 11)", "0 to 10"),
    ("round(1, 1.5)", "0 to 10"),
    ("1 / 0", "division by zero"),
    ("1 / (r1 - r1)", "division by zero"),
    ("missing + 1", "unknown name 'missing'"),
    ("1e999", "too large"),
    ("1e15 * 10", "too large"),
    ("1e15 * 1e15", "too large"),
    ("2 [ 3", "'['"),
    ("a b", "unexpected"),
    (")", "unexpected"),
    ("min(1 2)", "expected ')'"),
])
def test_rejections(expr, reason):
    with pytest.raises(ExprError) as info:
        evaluate(expr, {"r1": 1})
    assert reason in str(info.value)


def test_length_and_depth_limits():
    ok = "1+" * 99 + "1"  # 199 characters
    assert len(ok) == 199 and evaluate(ok, {}) == 100
    with pytest.raises(ExprError, match="longer than 200"):
        evaluate("1+" * 100 + "1", {})
    assert evaluate("(" * 19 + "1" + ")" * 19, {}) == 1  # depth 20 with the outer sum
    with pytest.raises(ExprError, match="deeper than 20"):
        evaluate("(" * 20 + "1" + ")" * 20, {})
    with pytest.raises(ExprError, match="deeper than 20"):
        evaluate("-" * 25 + "1", {})
    assert evaluate("(((1)))", {}, ExprLimits(max_depth=4)) == 1
    with pytest.raises(ExprError, match="deeper than 3"):
        evaluate("(((1)))", {}, ExprLimits(max_depth=3))


def test_limits_argument_other_than_expr_limits_gives_the_defaults():
    assert evaluate("1 + 1", {}, TableLimits()) == 2
    with pytest.raises(ExprError, match="longer than 200"):
        evaluate("1+" * 100 + "1", {}, TableLimits())


def test_names_in_order_without_functions_and_repeats():
    assert names_in("round(r2 / r1, 2) + r1 + max(r3, 1)") == ("r2", "r1", "r3")
    assert names_in("1 + 2") == ()
    with pytest.raises(ExprError):
        names_in("r1 ** 2")


def test_value_is_float_even_for_int_input_and_nonfinite_input_rejected():
    assert isinstance(evaluate("r1", {"r1": 3}), float)
    with pytest.raises(ExprError, match="too large"):
        evaluate("r1", {"r1": float("inf")})


def test_a_huge_integer_value_is_an_expression_error_not_an_overflow():
    with pytest.raises(ExprError):
        evaluate("a + 1", {"a": 10 ** 400})
