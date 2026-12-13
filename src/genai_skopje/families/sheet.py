"""The sheet of facts of a family (30.11.2026): the labels F1, F2, ... in order and the size limit. The facts that do
not fit are left out, the first one always stays, and the number left out is counted."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from genai_skopje.gtfs.facts import Fact, _text

_LABEL = re.compile(r"\s*\[?\s*F(\d+)\s*\]?\s*", re.IGNORECASE)

# A label as a word of an answer (upper case F, as the sheet writes it), alone or in a bracket with others.
_BARE = re.compile(r"(?<![\w.])F(\d+)(?!\w)")
_BRACKETED = re.compile(r"[(\[]\s*(F\d+(?:\s*[,;/]\s*F\d+)*)\s*[)\]]")


@dataclass(frozen=True)
class Sheet:
    """The facts that fit (the label of facts[i] is F{i + 1}), their lines, and how many the limit left out."""
    facts: tuple[Fact, ...]
    lines: tuple[str, ...]
    omitted: int

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def labels(self) -> tuple[str, ...]:
        return tuple(f"F{number}" for number in range(1, len(self.facts) + 1))

    def indexes(self, cited: Iterable[object]) -> list[int]:
        """The positions of the facts named by labels such as "F3" or "[F3]", in the order named, without repeats;
        a label outside the sheet or not a label is left out."""
        found: list[int] = []
        for item in cited:
            match = _LABEL.fullmatch(item) if isinstance(item, str) else None
            if match is not None and 1 <= int(match[1]) <= len(self.facts) and int(match[1]) - 1 not in found:
                found.append(int(match[1]) - 1)
        return found

    def _inline(self, number: str, limit: int) -> str | None:
        """`name: value` of the fact labelled F<number>, None when the label is not in the sheet or the text is longer
        than `limit`."""
        index = int(number) - 1
        if not 0 <= index < len(self.facts):
            return None
        fact = self.facts[index]
        unit = f" {fact.unit}" if fact.unit else ""
        text = f"{fact.name}: {_text(fact.value)}{unit}"
        return text if len(text) <= limit else None

    def unlabel(self, answer: str, limit: int) -> str:
        """The answer without the labels of the sheet (the labels belong to "facts", never to the text): a label
        alone becomes `name: value` of its fact when that is at most `limit` characters, else it goes, and a bracket
        around labels goes with them (a single short one is written as the text, without the bracket). Labels the sheet
        does not have stay."""
        def bracket(match: re.Match[str]) -> str:
            numbers = re.findall(r"\d+", match.group(1))
            if len(numbers) == 1 and not 1 <= int(numbers[0]) <= len(self.facts):
                return match.group()
            return (self._inline(numbers[0], limit) or "") if len(numbers) == 1 else ""

        def bare(match: re.Match[str]) -> str:
            known = 1 <= int(match.group(1)) <= len(self.facts)
            return (self._inline(match.group(1), limit) or "") if known else match.group()

        text = _BARE.sub(bare, _BRACKETED.sub(bracket, answer))
        text = re.sub(r"[ \t]{2,}", " ", re.sub(r"\s+([,.;:])", r"\1", text))
        return text.strip()


def build_sheet(facts: Sequence[Fact], max_chars: int) -> Sheet:
    kept: list[Fact] = []
    lines: list[str] = []
    size = 0
    for number, fact in enumerate(facts, start=1):
        line = fact.render(f"F{number}")
        if kept and size + len(line) + 1 > max_chars:
            break
        kept.append(fact)
        lines.append(line)
        size += len(line) + 1
    return Sheet(tuple(kept), tuple(lines), len(facts) - len(kept))
