"""How a hit is written in the pack (package V2, 16.11.2026): a header line `[E3] S1 plan.md, lines 10-14` and the
text of the place. Parts of the same place (a long line or row cut by its reader) are one block, in the order of the
place's whole text when it can be read again: adjacent parts join, and "…" marks a gap or a cut end at a word
boundary (review round 1, 16.11.2026). When it cannot, the first part comes first, then the others, each after "…".

A row of a table with its fields is one CSV line, `[E4] S2 row 12: 1,x,,3`, after a line with the table's columns
the first time a row of that source (or with other columns) is given. A row of a large table, which the index keeps
without its fields, is given as text."""

import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass, field

from genai_skopje.readers import Piece
from genai_skopje.readers.jsondoc import scalar_text
from genai_skopje.retrieval.rank import Hit

CUT = "…"


@dataclass
class Place:
    """The hits of one place of one source: the best one first, and the parts of its text."""
    hit: Hit
    parts: list[Piece] = field(default_factory=list)

    @property
    def head(self) -> Piece:
        return self._ordered()[0]

    @property
    def text(self) -> str:
        parts = self._ordered()
        head = (CUT if parts[0].continued else "") + parts[0].text
        return head + "".join(CUT + piece.text for piece in parts[1:])

    def joined(self, whole: str | None) -> str:
        """The parts in the order of `whole`, the text of the whole place: adjacent parts join without a mark, and
        "…" marks a gap or a cut end, never inside a word (review round 1, 16.11.2026). Without `whole`, or when a
        part is not in it, `text`."""
        starts = [whole.find(piece.text) for piece in self.parts] if whole is not None else [-1]
        if min(starts) < 0:
            return self.text
        spans: list[list[int]] = []
        for start, end in sorted({(start, start + len(piece.text)) for start, piece in zip(starts, self.parts)}):
            if spans and start <= spans[-1][1]:
                spans[-1][1] = max(spans[-1][1], end)
            else:
                spans.append([start, end])
        segments = []
        for start, end in spans:
            while 0 < start < end and _word(whole[start - 1]) and _word(whole[start]):
                start += 1
            while start < end < len(whole) and _word(whole[end - 1]) and _word(whole[end]):
                end -= 1
            segments.append(whole[start:end].strip())
        lead = CUT if spans[0][0] > 0 else ""
        tail = CUT if spans[-1][1] < len(whole) else ""
        return lead + CUT.join(segment for segment in segments if segment) + tail

    def _ordered(self) -> list[Piece]:
        # A part that does not go on from another comes first; sorted() keeps the order of the hits otherwise.
        return sorted(self.parts, key=lambda piece: piece.continued)


def _word(char: str) -> bool:
    return char.isalnum() or char == "_"


def places(hits: Sequence[Hit]) -> list[Place]:
    """The hits grouped by (source, cited locator), in the order of their best hit."""
    found: dict[tuple, Place] = {}
    for hit in hits:
        found.setdefault((hit.source_id, hit.locator), Place(hit)).parts.append(hit.chunk.piece)
    return list(found.values())


def piece_block(label: str, alias: str, citation: str, text: str) -> str:
    return f"[{label}] {alias} {citation}\n{text}\n"


def csv_line(values: Sequence[object]) -> str:
    """Values as one CSV record, quoted where they hold a comma, a quote or a line break."""
    out = io.StringIO()
    csv.writer(out, lineterminator="").writerow(["" if value is None else scalar_text(value) for value in values])
    return out.getvalue()


def columns_line(alias: str, file: str, names: Sequence[str]) -> str:
    return f"{alias} {file} columns: {csv_line(names)}\n"


def row_block(label: str, alias: str, locator: str, values: str) -> str:
    """A row of a table: `[E4] S2 row 12: 1,x,,3`, or by its key, `[E4] S2 reference=LMP101: ...`."""
    return f"[{label}] {alias} {locator}: {values}\n"
