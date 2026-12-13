"""The column glossary (family F02, experiment): what the documents beside the tables say about each column, and the
legends of coded columns. Pure functions, no I/O, no model; nothing about a real data set is known here."""

import json
import re
from collections.abc import Iterator, Sequence

from genai_skopje.tables.documents import flatten_json

__all__ = ["build_glossary", "legend"]

_ID_KEYS = ("name", "field", "id")
_TEXT_KEYS = ("description", "title", "label")
_BULLET = r"^\s*(?:[-*•]\s+)?"
_SEPARATOR = r"(?:\s*[:=]\s*|\s+[-–—]\s+)"
_PAIR = re.compile(r"(?<![\w.])([\w.+-]{1,12})\s*[:=]\s*([^,;|\n]+?)\s*(?=[,;|\n]|$|\s+[\w.+-]{1,12}\s*[:=])")


def _text_entries(text: str, column: str) -> list[str]:
    pattern = re.compile(_BULLET + re.escape(column) + _SEPARATOR + r"(.+?)\s*$", re.IGNORECASE)
    return [m.group(1) for m in (pattern.match(line) for line in text.splitlines()) if m]


def _objects(node: object) -> Iterator[dict]:
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _objects(value)
    elif isinstance(node, list):
        for value in node:
            yield from _objects(value)


def _json_entries(text: str, column: str) -> list[tuple[str, dict]] | None:
    """(description, object) per JSON object that names the column; None when the text is not JSON."""
    if flatten_json(text) is None:
        return None
    found = []
    for obj in _objects(json.loads(text)):
        ids = [obj[k] for k in _ID_KEYS if isinstance(obj.get(k), str)]
        if not any(i.strip().lower() == column.lower() for i in ids):
            continue
        parts = [" ".join(obj[k].split()) for k in _TEXT_KEYS if isinstance(obj.get(k), str) and obj[k].strip()]
        for k in ("units", "unit"):
            if isinstance(obj.get(k), str) and obj[k].strip():
                parts.append(f"units: {obj[k].strip()}")
                break
        found.append((". ".join(parts), obj))
    return found


def _entries(text: str, column: str) -> list[tuple[str, dict]]:
    as_json = _json_entries(text, column)
    if as_json is not None:
        return as_json
    return [(entry, {}) for entry in _text_entries(text, column)]


def build_glossary(documents: Sequence[tuple[str, str]], columns: Sequence[str]) -> dict[str, str]:
    """For each column the description the documents give, `name: description`, several joined with ` | `. A column
    no document describes is absent."""
    out: dict[str, str] = {}
    for column in columns:
        parts = []
        for name, text in documents:
            descriptions = [d for d, _ in _entries(text, column) if d]
            if descriptions:
                parts.append(f"{name}: " + "; ".join(descriptions))
        if parts:
            out[column] = " | ".join(parts)
    return out


def _legend_from_text(text: str) -> dict[str, str]:
    pairs = {m.group(1): m.group(2).strip() for m in _PAIR.finditer(text)}
    return pairs if len(pairs) >= 2 else {}


def legend(documents: Sequence[tuple[str, str]], column: str) -> list[tuple[str, dict[str, str]]]:
    """Per document, a code -> meaning map when the description of the column holds a legend (`1: a, 2: b`,
    `1 = a; 2 = b`, or a JSON object of codes); documents without one are left out."""
    out = []
    for name, text in documents:
        codes: dict[str, str] = {}
        for description, obj in _entries(text, column):
            codes.update(_legend_from_text(description))
            for value in obj.values():
                if isinstance(value, dict) and value and all(isinstance(v, str) for v in value.values()):
                    codes.update({str(k): " ".join(v.split()) for k, v in value.items()})
        if codes:
            out.append((name, codes))
    return out
