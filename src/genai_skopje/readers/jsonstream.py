"""JSON over max_json_bytes, read as a stream (package B1a, 15.11.2026).

Only two shapes are streamed: a FeatureCollection, whose features are read one by one, and a top-level array, whose
items are read one by one. Each value is decoded with JSONDecoder.raw_decode from a buffer that never holds more
than json_stream_buffer_bytes characters; a bigger value, or any other large JSON, is too_large. The pieces are
those of the whole-document reader, so a file gives the same pieces whatever its size.
"""

import json
import re
from collections.abc import Iterator

from genai_skopje.config import ReaderSettings
from genai_skopje.readers import Input, Piece, ReadError
from genai_skopje.readers.encoding import head_text, text_blocks
from genai_skopje.readers.jsondoc import array_pieces, depth, feature_pieces, members_pieces

_COLLECTION = "FeatureCollection"
_FEATURES = "features"
_WHITE_SPACE = " \t\r\n"
# A JSON string, or one of the characters that give a JSON text its structure.
_TOKEN = re.compile(r'"(?:[^"\\]|\\.)*"|[{}\[\]:,]')
# What may still follow inside a number, and the literals a cut text may have started (json reads NaN and
# Infinity too).
_NUMBER_TAIL = re.compile(r"[0-9.eE+-]*")
_LITERALS = ("true", "false", "null", "NaN", "Infinity", "-Infinity")
_ESCAPE_LENGTH = len("\\u0000")


def top_level_type(text: str) -> str | None:
    """The string value of "type" in the top-level object, as far as `text`, the start of a file, shows it."""
    level, key, previous = 0, None, None
    for match in _TOKEN.finditer(text):
        token = match.group()
        if token in "{[":
            if level == 0 and token == "[":
                return None
            level += 1
        elif token in "}]":
            level -= 1
        elif token == ":" and level == 1:
            key = previous
        elif token.startswith('"') and level == 1 and previous == ":" and key == '"type"':
            return json.loads(token)
        previous = token
    return None


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def incomplete(error: json.JSONDecodeError, text: str) -> bool:
    """Whether JSON failed to decode only because `text` stops too early, so more text may still make it valid:
    nothing after the error, a string that is not closed, or the start of a number or a literal."""
    rest = text[error.pos:].lstrip(_WHITE_SPACE)
    return (not rest or error.msg.startswith("Unterminated string") or bool(_NUMBER_TAIL.fullmatch(rest))
            or (error.msg.startswith("Invalid \\uXXXX escape") and len(rest) < _ESCAPE_LENGTH)
            or any(word.startswith(rest) for word in _LITERALS))


class _Stream:
    def __init__(self, inp: Input, settings: ReaderSettings) -> None:
        self.name, self.limit = inp.name, settings.json_stream_buffer_bytes
        self.blocks = text_blocks(inp, settings)
        self.buffer, self.at, self.done = "", 0, False
        self.decoder = json.JSONDecoder()

    def _more(self) -> None:
        block = next(self.blocks, None)
        if block is None:
            self.done = True
            return
        self.buffer, self.at = self.buffer[self.at:] + block, 0
        if len(self.buffer) > self.limit:
            raise ReadError("too_large", f"{self.name} has a value over {self.limit} characters, the limit of the "
                                         f"stream buffer.")

    def peek(self) -> str:
        """The next character that is not white space, or "" at the end."""
        while True:
            while self.at < len(self.buffer) and self.buffer[self.at] in _WHITE_SPACE:
                self.at += 1
            if self.at < len(self.buffer) or self.done:
                return self.buffer[self.at:self.at + 1]
            self._more()

    def take(self, allowed: str) -> str:
        char = self.peek()
        if not char or char not in allowed:
            raise self.damaged()
        self.at += 1
        return char

    def value(self) -> object:
        self.peek()
        while True:
            try:
                value, end = self.decoder.raw_decode(self.buffer, self.at)
            except json.JSONDecodeError as error:
                # More text helps only when the buffer stops too early; bad data is damaged at once, never a
                # "too large" value that fills the buffer (review, 15.11.2026).
                if self.done or not incomplete(error, self.buffer):
                    raise self.damaged() from None
                self._more()
                continue
            except RecursionError:
                raise ReadError("damaged", f"{self.name} is nested too deeply to read.") from None
            # A number that the buffer's end may cut, as "21." or "12e" decode as 21 and 12: decode again with
            # more text (review, 15.11.2026).
            if _is_number(value) and not self.done and _NUMBER_TAIL.fullmatch(self.buffer, end):
                self._more()
                continue
            self.at = end
            return value

    def damaged(self) -> ReadError:
        return ReadError("damaged", f"{self.name} is cut off or not valid JSON.")


def _checked(value: object, level: int, settings: ReaderSettings, name: str) -> object:
    if level + depth(value) > settings.max_json_depth:
        raise ReadError("damaged", f"{name} is nested deeper than {settings.max_json_depth} levels.")
    return value


def _items(stream: _Stream) -> Iterator[None]:
    """Moves over the items of an array whose "[" was taken; yields when the next item starts."""
    if stream.peek() == "]":
        stream.at += 1
        return
    while True:
        yield
        if stream.take(",]") == "]":
            return


def _array(stream: _Stream, settings: ReaderSettings) -> Iterator[Piece]:
    stream.take("[")
    # The same rule as for an array read whole (decision of 15.11.2026).
    yield from array_pieces(((index, _checked(stream.value(), 1, settings, stream.name))
                             for index, _ in enumerate(_items(stream))), (), settings)


def _collection(stream: _Stream, settings: ReaderSettings) -> Iterator[Piece]:
    stream.take("{")
    # Members before and after the features make one piece after them, as when the file is read whole.
    members: dict = {}
    while True:
        key = stream.value()
        if not isinstance(key, str):
            raise stream.damaged()
        stream.take(":")
        if key == _FEATURES:
            yield from _features(stream, settings)
        else:
            members[key] = _checked(stream.value(), 1, settings, stream.name)
        if stream.take(",}") == "}":
            break
    yield from members_pieces(members, settings)


def _features(stream: _Stream, settings: ReaderSettings) -> Iterator[Piece]:
    if stream.peek() != "[":
        raise ReadError("damaged", f"{stream.name} has no list of features.")
    stream.take("[")
    for number, _ in enumerate(_items(stream), start=1):
        feature = _checked(stream.value(), 2, settings, stream.name)
        if not isinstance(feature, dict):
            raise ReadError("damaged", f"{stream.name} has no list of features.")
        yield from feature_pieces(number, feature, settings)


def stream_pieces(inp: Input, settings: ReaderSettings) -> Iterator[Piece]:
    start, _ = head_text(inp, settings)
    first = start.lstrip(_WHITE_SPACE)[:1]
    if not (first == "[" or (first == "{" and top_level_type(start) == _COLLECTION)):
        raise ReadError("too_large", f"{inp.name} has {inp.size} bytes, over the limit of {settings.max_json_bytes} "
                                     f"for reading it whole, and is neither a FeatureCollection nor an array.")
    return _stream(inp, settings, first)


def _stream(inp: Input, settings: ReaderSettings, first: str) -> Iterator[Piece]:
    stream = _Stream(inp, settings)
    yield from _array(stream, settings) if first == "[" else _collection(stream, settings)
    if stream.peek():
        raise stream.damaged()
