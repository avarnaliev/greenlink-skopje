"""Plain text and markdown: a piece per paragraph, cited by its lines, or per markdown section, cited by its
heading and lines (package B1a, 15.11.2026).

Lines are counted from 1 after CRLF and a lone CR became line ends. A paragraph longer than max_chunk_chars is
split between lines, and a single line longer than that is split inside it but keeps its line number.
"""

import re
from collections.abc import Callable, Iterator
from itertools import islice

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Line, Lines, Locator, LocatorError, Section, format_locator
from genai_skopje.readers import Input, Piece, ReaderSpec
from genai_skopje.readers.encoding import detect_encoding, text_lines

Locate = Callable[[int, int], Locator]


def lines_locator(first: int, last: int) -> Locator:
    return Line(first) if first == last else Lines(first, last)


class Packer:
    """Gathers numbered lines into pieces of at most `limit` characters; blank lines at a piece's ends are left
    out. The memory it holds is bounded by the limit, so a reader can stream a file of any size."""

    def __init__(self, limit: int, locate: Locate = lines_locator) -> None:
        self.limit, self.locate = limit, locate
        self.lines: list[tuple[int, str]] = []
        self.size = 0

    def add(self, number: int, line: str) -> Iterator[Piece]:
        if not self.lines and not line.strip():
            return
        if len(line) > self.limit:
            yield from self.flush()
            for start in range(0, len(line), self.limit):
                yield Piece(self.locate(number, number), line[start:start + self.limit], continued=start > 0)
            return
        if self.lines and self.size + 1 + len(line) > self.limit:
            yield from self.flush()
            if not line.strip():
                return
        self.size += len(line) + (1 if self.lines else 0)
        self.lines.append((number, line))

    def flush(self) -> Iterator[Piece]:
        while self.lines and not self.lines[-1][1].strip():
            self.lines.pop()
        if self.lines:
            yield Piece(self.locate(self.lines[0][0], self.lines[-1][0]), "\n".join(line for _, line in self.lines))
        self.lines, self.size = [], 0


def numbered(inp: Input, settings: ReaderSettings) -> Iterator[tuple[int, str]]:
    return enumerate(text_lines(inp, settings), start=1)


def _read(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    packer = Packer(settings.max_chunk_chars)
    for number, line in numbered(inp, settings):
        yield from packer.add(number, line) if line.strip() else packer.flush()
    yield from packer.flush()


def line_range(inp: Input, settings: ReaderSettings, first: int, last: int) -> str | None:
    """Lines first..last joined, cut at max_chunk_chars; None when the text has fewer lines."""
    found, size = [], 0
    for number, line in islice(numbered(inp, settings), first - 1, last):
        if size <= settings.max_chunk_chars:
            found.append(line)
            size += len(line) + 1
        last_seen = number
    if not found or last_seen < last:
        return None
    return "\n".join(found)[:settings.max_chunk_chars]


def _resolve(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    match locator:
        case Line(line):
            return line_range(inp, settings, line, line)
        case Lines(first, last):
            return line_range(inp, settings, first, last)
    return None


TEXT = ReaderSpec("text", 1, _read, _resolve, detect_encoding)

# Markdown: a heading starts a section that runs to the next heading. ATX headings have 1 to 6 "#" and a space;
# a setext heading is a line underlined with "=" or "-". Nothing inside a fenced code block is a heading.
_ATX = re.compile(r" {0,3}#{1,6}(?:[ \t]+(?P<title>.*?))?(?:[ \t]+#+)?[ \t]*")
_SETEXT_UNDERLINE = re.compile(r" {0,3}(?:=+|-+)[ \t]*")
_FENCE = re.compile(r" {0,3}(?P<fence>`{3,}|~{3,})")


def _marked(lines: Iterator[tuple[int, str]]) -> Iterator[tuple[int, str, str | None]]:
    """(number, line, the title when the line is a heading, else None). A line is held back one step, because a
    setext underline on the next line makes it a heading."""
    fence = ""
    held: tuple[int, str] | None = None
    for number, line in lines:
        if held is not None:
            previous, held = held, None
            if _SETEXT_UNDERLINE.fullmatch(line):
                yield previous[0], previous[1], previous[1].strip()
                yield number, line, None
                continue
            yield previous[0], previous[1], None
        opening = _FENCE.match(line)
        if fence:
            # A fence closes with the same character, at least as long, and nothing after it.
            if opening and opening["fence"][0] == fence[0] and len(opening["fence"]) >= len(fence) \
                    and not line[opening.end():].strip():
                fence = ""
            yield number, line, None
        elif opening:
            fence = opening["fence"]
            yield number, line, None
        elif heading := _ATX.fullmatch(line):
            yield number, line, (heading["title"] or "").strip()
        elif line.strip() and not _SETEXT_UNDERLINE.fullmatch(line):
            held = (number, line)
        else:
            yield number, line, None
    if held is not None:
        yield held[0], held[1], None


def has_headings(text: str) -> bool:
    return any(title is not None for _, _, title in _marked(enumerate(text.splitlines(), start=1)))


def section_locate(title: str) -> Locate:
    try:
        format_locator(Section(title, 1, 1))
    except LocatorError:
        # A title with a quote, "|" or spaces at its ends cannot be cited; its lines can (15.11.2026).
        return lines_locator
    return lambda first, last: Section(title, first, last)


def _read_markdown(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    packer, in_section = Packer(settings.max_chunk_chars), False
    for number, line, title in _marked(numbered(inp, settings)):
        if title is not None:
            yield from packer.flush()
            packer, in_section = Packer(settings.max_chunk_chars, section_locate(title)), True
        # Before the first heading, paragraphs are pieces as in plain text.
        yield from packer.add(number, line) if in_section or line.strip() else packer.flush()
    yield from packer.flush()


def _section_text(inp: Input, settings: ReaderSettings, title: str, first: int, last: int) -> str | None:
    """Lines first..last when they lie in one section with this title, cut at max_chunk_chars."""
    current, found = None, []
    for number, line, heading in _marked(numbered(inp, settings)):
        if heading is not None:
            if first < number <= last:
                return None
            current = heading
        if number == first and current != title:
            return None
        if first <= number <= last:
            found.append(line)
        if number >= last:
            break
    return "\n".join(found)[:settings.max_chunk_chars] if len(found) == last - first + 1 else None


def _resolve_markdown(inp: Input, locator: Locator, settings: ReaderSettings) -> str | None:
    if isinstance(locator, Section):
        return _section_text(inp, settings, locator.title, locator.first, locator.last)
    return _resolve(inp, locator, settings)


MARKDOWN = ReaderSpec("markdown", 1, _read_markdown, _resolve_markdown, detect_encoding)
