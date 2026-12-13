"""A safe, streamed XML parser for the workbook readers (package B1b, 15.11.2026).

It is expat, fed a block at a time, so a part of any size is never held whole. A document that declares an entity,
or refers to one an external DTD would declare, is unsupported: no entity is ever expanded, so neither the "billion
laughs" nor an entity that reads a file can run, an external DTD is never fetched, and no text is silently left
out. The five predefined entities (&amp; and the like) and character references are read. Nesting deeper than
max_markup_depth is damaged, as is XML that is not well-formed; the message gives the position only, never the
content.

Names come as the document writes them, with their prefixes; a reader finds the prefix of a namespace by its
declaration (namespace_prefix).
"""

from collections.abc import Iterator
from typing import BinaryIO
from xml.parsers import expat

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import ReadError

START, END, TEXT = "start", "end", "text"
Event = tuple


class _Entity(Exception):
    pass


class _TooDeep(Exception):
    pass


def xml_events(stream: BinaryIO, name: str, settings: ReaderSettings) -> Iterator[Event]:
    """(START, name, attributes), (END, name) and (TEXT, characters), in document order. `name` says which file
    and part this is, for the messages."""
    events: list[Event] = []
    depth = 0

    def start(tag: str, attributes: dict[str, str]) -> None:
        nonlocal depth
        depth += 1
        if depth > settings.max_markup_depth:
            raise _TooDeep
        events.append((START, tag, attributes))

    def end(tag: str) -> None:
        nonlocal depth
        depth -= 1
        events.append((END, tag))

    def entity(*_: object) -> None:
        raise _Entity

    parser = expat.ParserCreate()
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = lambda data: events.append((TEXT, data))
    parser.EntityDeclHandler = parser.SkippedEntityHandler = entity
    try:
        while block := stream.read(settings.sniff_bytes):
            parser.Parse(block, False)
            yield from events
            events.clear()
        parser.Parse(b"", True)
        yield from events
    except _Entity:
        raise ReadError("unsupported", f"{name} has an entity; entities are not expanded.") from None
    except _TooDeep:
        raise ReadError("damaged", f"{name} is nested deeper than {settings.max_markup_depth} levels.") from None
    except expat.ExpatError as error:
        raise ReadError("damaged", f"{name} is not well-formed XML ({expat.ErrorString(error.code)}, line "
                                   f"{error.lineno}, column {error.offset}).") from None


def namespace_prefix(attributes: dict[str, str], uri: str) -> str | None:
    """The prefix with its colon ("x:") that the attributes of an element declare for a namespace; "" when it is
    the default namespace there, None when they do not declare it."""
    for key, value in attributes.items():
        if value == uri and (key == "xmlns" or key.startswith("xmlns:")):
            return key[len("xmlns:"):] + ":" if key != "xmlns" else ""
    return None
