"""Documents beside the tables (family F02, experiment): a JSON document becomes plain `path = value` lines, any other
text stays as it is, and the block that goes into a prompt is cut to the limits. Pure functions, no I/O."""

import json
from collections.abc import Sequence

from genai_skopje.tables.base import TableLimits

__all__ = ["flatten_json", "documents_block"]


def _reject_constant(name: str):
    raise ValueError(name)


def _walk(node: object, path: str, lines: list[str]) -> None:
    if isinstance(node, dict):
        if not node and path:
            lines.append(f"{path} = {{}}")
        for key, value in node.items():
            _walk(value, f"{path}.{key}" if path else key, lines)
    elif isinstance(node, list):
        if not node and path:
            lines.append(f"{path} = []")
        for index, value in enumerate(node):
            _walk(value, f"{path}[{index}]", lines)
    elif isinstance(node, str):
        lines.append(f"{path} = {node}")
    else:
        lines.append(f"{path} = {json.dumps(node)}")


def flatten_json(text: str) -> list[str] | None:
    """Lines `a.b[0].c = value` of a JSON object or array; None when the text is not one (so it is read as text)."""
    try:
        node = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(node, (dict, list)):
        return None
    lines: list[str] = []
    try:
        _walk(node, "", lines)
    except RecursionError:
        return None
    return lines


def _body(text: str, limits: TableLimits) -> str:
    lines = flatten_json(text)
    body = text.strip("\n") if lines is None else "\n".join(lines)
    if len(body) > limits.max_doc_chars:
        return f"{body[:limits.max_doc_chars]}\n[cut: shown {limits.max_doc_chars} of {len(body)} characters]"
    return body


def documents_block(docs: Sequence[tuple[str, str]], limits: TableLimits) -> str:
    """Each document under `== <name> ==`, cut to `max_doc_chars`; the whole is capped at `max_docs_chars` (not
    counting the last line): the first document that no longer fits and every later one are named in
    `[left out: <names>]`."""
    parts: list[str] = []
    used = 0
    for position, (name, text) in enumerate(docs):
        part = f"== {name} ==\n{_body(text, limits)}"
        if used + len(part) + (1 if parts else 0) > limits.max_docs_chars:
            names = ", ".join(n for n, _ in docs[position:])
            parts.append(f"[left out: {names}]")
            break
        used += len(part) + (1 if parts else 0)
        parts.append(part)
    return "\n".join(parts)
