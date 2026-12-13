"""The evidence lines of an answer (package V2, 16.11.2026).

The model cites labels of the pack with a claim each: ("E7:AB", "Total use in 2032 was 4,418.93 ML."). Each label
gives `SOURCE_ID | file, locator | claim` through format_locator and evidence_line, so the source ID is always that of
the place, also when two sources share a file name. A label is read in brackets or lower case, and a cell label may
name its row ("E7:AB7"), which must be the label's own. A claim loses "|" and line breaks and is cut to
claim_max_chars; an empty one is the label's text. A line is given once, at most max_evidence_lines of them; a label
that names nothing of the pack is returned, cut short, among the unknown.
"""

import re
from collections.abc import Sequence

from genai_skopje.evidence import evidence_line
from genai_skopje.locators import Cell, format_locator
from genai_skopje.packing.config import PackingSettings
from genai_skopje.packing.model import Citations, Label, Packed
from genai_skopje.packing.workbook import cut_text, split_cell

_LABEL = re.compile(r"(?P<label>[EG][1-9]\d*(?::(?P<column>[A-Z]{1,3})(?P<row>[1-9]\d*)?)?)")
_BREAKS = re.compile(r"[|\r\n\s]+")
# A number as an answer or a cell writes it: thousands with commas or none, a point before the decimals.
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# A number, and a percent after it: "%", " %", " percent" or " per cent".
_PERCENT = re.compile(rf"(?P<number>{_NUMBER.pattern})(?P<percent> ?%| per ?cent\b)?", re.IGNORECASE)
_MINUS = "−"
# Two floats this close are the same written number.
_CLOSE = 1e-9


def find_label(text: str, packed: Packed) -> Label | None:
    match = _LABEL.fullmatch(text.strip().strip("[]").strip().upper())
    if match is None:
        return None
    key = match["label"][:len(match["label"]) - len(match["row"] or "")]
    label = packed.labels.get(key)
    if label is not None and match["row"]:
        wanted = f"{match['column']}{match['row']}"
        return label if isinstance(label.locator, Cell) and label.locator.cell == wanted else None
    return label


def clean_claim(text: str, settings: PackingSettings) -> str:
    return cut_text(_BREAKS.sub(" ", text).strip(), settings.claim_max_chars)


def _number(text: str) -> tuple[float, int]:
    """(value, decimal places) of a number as written: "4,763" is (4763.0, 0), "-22.86" is (-22.86, 2)."""
    plain = text.replace(",", "")
    return float(plain), len(plain.partition(".")[2])


def _values(label: Label) -> list[tuple[float, bool]]:
    """(number, whether a percent of the answer may match it) of each number a label shows. What a cell or a text
    shows matches both, "6.43%" and "6.43"; a cell's stored value only a plain number ("0.0643"); a cell shown as a
    percent also its stored value times 100, both (the owner's decision of 16.11.2026)."""
    text = label.text.replace(_MINUS, "-")
    if not isinstance(label.locator, Cell):
        return [(_number(match["number"])[0], True) for match in _PERCENT.finditer(text)]
    shown, stored = split_cell(text)
    values = []
    match = _PERCENT.fullmatch(shown)
    if match:
        values.append((_number(match["number"])[0], True))
    if stored is not None and _NUMBER.fullmatch(stored):
        values.append((_number(stored)[0], False))
        if match and match["percent"]:
            values.append((_number(stored)[0] * 100, True))
    return values


def fallback_citations(answer: str, packed: Packed, settings: PackingSettings) -> tuple[tuple[str, str], ...]:
    """The labels whose number is one the answer writes (rounded to the places the answer gives), cell labels first,
    at most fallback_max_lines; a number of fewer than fallback_min_digits digits is ignored. A percent of the answer
    ("6.43%", "6.43 %", "6.43 percent") matches what a cell or text shows ("6.43%", "6.43") and the stored value
    times 100 of a cell shown as a percent, never a stored value as it is: "12.5%" is not a cell 0.125. A plain number
    matches what is shown and a stored value, never a stored value times 100 of a cell not shown as a percent. The
    minus sign U+2212 is a minus (the owner's decision of 16.11.2026). The claim is left empty, so evidence_lines gives
    the label's text (package V2 plan, 16.11.2026)."""
    numbers = [(*_number(match["number"]), bool(match["percent"]))
               for match in _PERCENT.finditer(answer.replace(_MINUS, "-"))
               if sum(char.isdigit() for char in match["number"]) >= settings.fallback_min_digits]
    ordered = sorted(packed.labels.values(), key=lambda label: not isinstance(label.locator, Cell))
    found = []
    for label in ordered:
        values = _values(label)
        if any((percent_ok or not percent) and abs(round(value, places) - number) < _CLOSE
               for number, places, percent in numbers for value, percent_ok in values):
            found.append((label.label, ""))
    return tuple(found[:settings.fallback_max_lines])


def evidence_lines(cited: Sequence[tuple[str, str]], packed: Packed, settings: PackingSettings) -> Citations:
    lines: list[str] = []
    unknown: list[str] = []
    for text, claim in cited:
        label = find_label(text, packed)
        if label is None:
            unknown.append(cut_text(text.strip(), settings.claim_max_chars))
            continue
        line = evidence_line(packed._sources[label.source_id], format_locator(label.locator),
                             clean_claim(claim, settings) or clean_claim(label.text, settings))
        if line not in lines:
            lines.append(line)
    return Citations(tuple(lines[:settings.max_evidence_lines]), tuple(unknown))
