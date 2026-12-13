"""Safe arithmetic for the analysis requests of family F02 (experiment): a tiny own tokenizer and recursive-descent
parser. Numbers, names of earlier results, + - * /, unary minus, parentheses and four functions; nothing else.

No eval, no exec, no attribute access, no `**`. Bounded: length, depth and the magnitude of every result.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

from genai_skopje.tables.base import round_half_up

__all__ = ["ExprError", "ExprLimits", "evaluate", "names_in"]


class ExprError(ValueError):
    """The expression is outside the grammar or cannot be computed; the message is the reason."""


@dataclass(frozen=True)
class ExprLimits:
    max_length: int = 200
    max_depth: int = 20
    # Largest magnitude of a number or an intermediate result.
    max_abs: float = 1e15
    max_args: int = 10
    # Most decimals round() may keep.
    max_decimals: int = 10


_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z][A-Za-z0-9_]*)|(.))")
_FUNCTIONS = {"round": (2, 2), "abs": (1, 1), "min": (2, 10), "max": (2, 10)}


def _limits(limits: object) -> ExprLimits:
    return limits if isinstance(limits, ExprLimits) else ExprLimits()


def _tokens(expr: str, limits: ExprLimits) -> list[tuple[str, str]]:
    if not expr.strip():
        raise ExprError("the expression is empty")
    if len(expr) > limits.max_length:
        raise ExprError(f"the expression is longer than {limits.max_length} characters")
    if "__" in expr:
        raise ExprError("'__' is not allowed")
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        if not expr[pos:].strip():
            break
        m = _TOKEN.match(expr, pos)
        if m is None:  # pragma: no cover - the last group matches any character
            raise ExprError("cannot read the expression")
        pos = m.end()
        if m.group(1) is not None:
            tokens.append(("num", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("name", m.group(2)))
        else:
            char = m.group(3)
            if char not in "+-*/(),":
                raise ExprError(f"the character {char!r} is not allowed")
            if char == "*" and expr[pos:pos + 1] == "*":
                raise ExprError("'**' is not allowed")
            tokens.append(("op", char))
    return tokens


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]], limits: ExprLimits):
        self.tokens = tokens
        self.limits = limits
        self.pos = 0
        self.depth = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else ("end", "")

    def take(self) -> tuple[str, str]:
        token = self.peek()
        self.pos += 1
        return token

    def expect(self, char: str) -> None:
        if self.take() != ("op", char):
            raise ExprError(f"expected '{char}'")

    def enter(self) -> None:
        self.depth += 1
        if self.depth > self.limits.max_depth:
            raise ExprError(f"the expression is nested deeper than {self.limits.max_depth}")

    def parse(self) -> tuple:
        node = self.sum()
        if self.peek()[0] != "end":
            raise ExprError(f"unexpected '{self.peek()[1]}'")
        return node

    def sum(self) -> tuple:
        self.enter()
        node = self.product()
        while self.peek() in (("op", "+"), ("op", "-")):
            node = ("bin", self.take()[1], node, self.product())
        self.depth -= 1
        return node

    def product(self) -> tuple:
        node = self.unary()
        while self.peek() in (("op", "*"), ("op", "/")):
            node = ("bin", self.take()[1], node, self.unary())
        return node

    def unary(self) -> tuple:
        if self.peek() == ("op", "-"):
            self.take()
            self.enter()
            node = ("neg", self.unary())
            self.depth -= 1
            return node
        return self.primary()

    def primary(self) -> tuple:
        kind, text = self.take()
        if kind == "num":
            value = float(text)
            if not math.isfinite(value) or value > self.limits.max_abs:
                raise ExprError(f"the number {text} is too large")
            return ("num", value)
        if kind == "name":
            if self.peek() != ("op", "("):
                return ("name", text)
            return self.call(text)
        if (kind, text) == ("op", "("):
            node = self.sum()
            self.expect(")")
            return node
        raise ExprError("the expression ends too early" if kind == "end" else f"unexpected '{text}'")

    def call(self, name: str) -> tuple:
        if name not in _FUNCTIONS:
            raise ExprError(f"unknown function '{name}'")
        self.take()
        args = [self.sum()]
        while self.peek() == ("op", ","):
            self.take()
            args.append(self.sum())
        self.expect(")")
        low, high = _FUNCTIONS[name]
        if not low <= len(args) <= min(high, self.limits.max_args):
            raise ExprError(f"{name}() takes {low}" + ("" if low == high else f" to {high}") + " arguments")
        return ("call", name, tuple(args))


def _parse(expr: str, limits: object) -> tuple[tuple, ExprLimits]:
    lim = _limits(limits)
    return _Parser(_tokens(expr, lim), lim).parse(), lim


def _names(node: tuple, found: dict[str, None]) -> None:
    if node[0] == "name":
        found.setdefault(node[1])
    elif node[0] == "neg":
        _names(node[1], found)
    elif node[0] == "bin":
        _names(node[2], found)
        _names(node[3], found)
    elif node[0] == "call":
        for arg in node[2]:
            _names(arg, found)


def names_in(expr: str, limits: object = None) -> tuple[str, ...]:
    """The names an expression uses, in order of first use; ExprError when it is outside the grammar."""
    node, _ = _parse(expr, limits)
    found: dict[str, None] = {}
    _names(node, found)
    return tuple(found)


def _check(value: float, lim: ExprLimits) -> float:
    if not math.isfinite(value) or abs(value) > lim.max_abs:
        raise ExprError("the result is too large")
    return value


def _run(node: tuple, values: Mapping[str, float], lim: ExprLimits) -> float:
    kind = node[0]
    if kind == "num":
        return node[1]
    if kind == "name":
        if node[1] not in values:
            raise ExprError(f"unknown name '{node[1]}'")
        try:
            return _check(float(values[node[1]]), lim)
        except OverflowError:
            raise ExprError("the value of a name is too large") from None
    if kind == "neg":
        return -_run(node[1], values, lim)
    if kind == "bin":
        left, right = _run(node[2], values, lim), _run(node[3], values, lim)
        if node[1] == "+":
            return _check(left + right, lim)
        if node[1] == "-":
            return _check(left - right, lim)
        if node[1] == "*":
            return _check(left * right, lim)
        if right == 0:
            raise ExprError("division by zero")
        return _check(left / right, lim)
    args = [_run(arg, values, lim) for arg in node[2]]
    name = node[1]
    if name == "abs":
        return abs(args[0])
    if name == "min":
        return min(args)
    if name == "max":
        return max(args)
    digits = args[1]
    if digits != int(digits) or not 0 <= digits <= lim.max_decimals:
        raise ExprError(f"round() needs a whole number of decimals from 0 to {lim.max_decimals}")
    return round_half_up(args[0], int(digits))


def evaluate(expr: str, values: Mapping[str, float], limits: object = None) -> float:
    """The value of `expr` with the names taken from `values`. `limits` is an ExprLimits (anything else: defaults)."""
    node, lim = _parse(expr, limits)
    return _check(_run(node, values, lim), lim)
