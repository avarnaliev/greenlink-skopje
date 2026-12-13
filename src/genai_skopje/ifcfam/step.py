"""A whole-file reader of an ISO 10303-21 (STEP) IFC model for the IFC family (K11, 1.12.2026): every entity with its
arguments, geometry included (the streamed reader of readers/ifc.py skips geometry). Standard library only.

Values: a reference is `Ref` (an int subclass), a string is `str` (STEP escapes decoded), an enumeration is `Enum`
(the text between the dots), a number is `float` or `int`, `$` is None, `*` is DERIVED, a typed value such as
IFCLABEL('x') is `Typed`, a list is a tuple.
"""

import re
from dataclasses import dataclass

from genai_skopje.readers.ifc import _decode_step_str


class Ref(int):
    """A reference #n to another entity."""


class Enum(str):
    """An enumeration value .X. (the text without the dots)."""


@dataclass(frozen=True)
class Typed:
    """A typed value, e.g. IFCLABEL('x'): the type in upper case and its arguments."""
    type: str
    args: tuple


DERIVED = "*"

_TOKEN = re.compile(r"""
    \s*(?:
      (?P<str>'(?:[^']|'')*')
    | (?P<ref>\#\d+)
    | (?P<enum>\.[A-Z0-9_]+\.)
    | (?P<num>[+-]?(?:\d+\.?\d*(?:[Ee][+-]?\d+)?|\.\d+(?:[Ee][+-]?\d+)?))
    | (?P<word>[A-Z][A-Z0-9_]*)
    | (?P<punct>[(),$*])
    )""", re.VERBOSE)
_ENTITY = re.compile(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\(")
_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)


class StepError(ValueError):
    """The text is not a STEP model this reader can read."""


@dataclass
class StepModel:
    """The header schema and the entities by id: (TYPE in upper case, arguments), and the texts of the header's
    FILE_DESCRIPTION (export options and the like)."""
    schema: str
    entities: dict[int, tuple[str, tuple]]
    description: tuple[str, ...] = ()

    def of_type(self, *types: str) -> list[int]:
        wanted = {item.upper() for item in types}
        return sorted(eid for eid, (etype, _) in self.entities.items() if etype in wanted)

    def get(self, ref: object) -> tuple[str, tuple] | None:
        return self.entities.get(int(ref)) if isinstance(ref, Ref) else None


def _parse_args(text: str, pos: int, name: str, max_token_chars: int | None = None) -> tuple[tuple, int]:
    """The list that starts after an opening bracket at `pos`, and the position after its closing bracket."""
    stack: list[list] = [[]]
    while True:
        match = _TOKEN.match(text, pos)
        if match is None:
            raise StepError(f"{name}: unreadable STEP at {pos}")
        pos = match.end()
        kind = match.lastgroup
        value = match.group(kind)
        if max_token_chars is not None and kind in ("str", "num") and len(value) > max_token_chars:
            raise StepError(f"{name}: a value longer than {max_token_chars} characters at {pos}")
        if kind == "punct" and value == "(":
            stack.append([])
            continue
        if kind == "punct" and value == ")":
            done: object = tuple(stack.pop())
            if not stack:
                return done, pos
            if stack[-1] and isinstance(stack[-1][-1], _WordMark):
                done = Typed(stack[-1].pop().word, done)
            stack[-1].append(done)
            continue
        if kind == "punct" and value == ",":
            continue
        if kind == "str":
            item: object = _decode_step_str(value[1:-1].replace("''", "'"), name)
        elif kind == "ref":
            item = Ref(int(value[1:]))
        elif kind == "enum":
            item = Enum(value[1:-1])
        elif kind == "num":
            item = float(value) if any(ch in value for ch in ".Ee") else int(value)
        elif kind == "word":
            stack[-1].append(_WordMark(value))
            continue
        elif value == "$":
            item = None
        else:
            item = DERIVED
        stack[-1].append(item)


@dataclass(frozen=True)
class _WordMark:
    word: str


def parse_step(text: str, name: str = "model", max_entities: int | None = None,
               max_token_chars: int | None = None) -> StepModel:
    """Every entity of the DATA section of a STEP text, with the schema of its header. More than `max_entities`
    entities, or a string or number longer than `max_token_chars`, is a StepError (None: no limit)."""
    schema_match = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", text)
    if not text.lstrip().startswith("ISO-10303-21") or schema_match is None:
        raise StepError(f"{name}: not a STEP model")
    start = text.find("DATA;")
    if start < 0:
        raise StepError(f"{name}: no DATA section")
    body = text[start + 5:]
    if "/*" in body:
        body = _COMMENT.sub(" ", body)
    entities: dict[int, tuple[str, tuple]] = {}
    pos = 0
    while True:
        match = _ENTITY.search(body, pos)
        if match is None:
            break
        args, pos = _parse_args(body, match.end(), name, max_token_chars)
        entities[int(match.group(1))] = (match.group(2).upper(), args)
        if max_entities is not None and len(entities) > max_entities:
            raise StepError(f"{name}: more than {max_entities} entities")
    if not entities:
        raise StepError(f"{name}: no entities")
    return StepModel(schema_match.group(1).strip(), entities, _description(text[:start], name))


def _description(header: str, name: str) -> tuple[str, ...]:
    """The strings of the first list of FILE_DESCRIPTION in the header, () when there is none."""
    match = re.search(r"FILE_DESCRIPTION\s*\(", header)
    if match is None:
        return ()
    try:
        args, _ = _parse_args(header, match.end(), name)
    except StepError:
        return ()
    first = args[0] if args else ()
    return tuple(item for item in (first if isinstance(first, tuple) else (first,)) if isinstance(item, str))
