"""The `figures` kind: numbers printed in the text of the paper that a part asks about and the arithmetic between them:
the share of a count in its whole, 100 minus a share, a count that fits printed percentages, a printed count checked
against its total, a quantity checked against a requirement. A fact exists only when one of these is computed. The
program finds the numbers and computes; nothing here is specific to one paper."""

import re
from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass

from genai_skopje.articles import figures, passages
from genai_skopje.articles.figures import Number, Threshold
from genai_skopje.articles.cells import split_code
from genai_skopje.articles.paper import Paper, Sentence
from genai_skopje.articles.words import (MAX_KEYS, Words, bare, has_phrase, page_refs, printed_numbers,
                                          without_units)
from genai_skopje.gtfs.facts import Fact

TOPIC = "articles"
_CORE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_IDENT = re.compile(r"(?<![\w.-])[A-Z]{1,4}[-.]\d+(?:[.-]\d+)*(?![\w])")
# A clause of a part around a quantity is looked for within this many characters of it.
_CLAUSE_CHARS = 300
_COUNT_AND_PERCENT = re.compile(r"(?<![\w.,])(\d[\d,]*)\s*\(\s*(\d+(?:\.\d+)?)\s*%\s*\)")


@dataclass(frozen=True)
class Source:
    """A text of the paper that holds a threshold: a sentence, or the text of a table row."""
    text: str
    page: int
    threshold: Threshold
    # The words of the text that are no unit of a number ("min. width" keeps "min"; "9 min" does not).
    words: frozenset[str]


def quote(text: str, count: int) -> str:
    """The first words of a text, to point at it."""
    pieces = text.split()
    return " ".join(pieces[:count]) + (" ..." if len(pieces) > count else "")


def _where(page: int, text: str, count: int) -> str:
    return (f"p. {page}, " if page >= 1 else "") + f"\"{quote(text, count)}\""


def _keys(keys: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(key for key in keys if key))[:MAX_KEYS]


def _fact(name: str, sentence: str, pages: Sequence[int], source_id: str, keys: Sequence[str]) -> Fact:
    return Fact(TOPIC, name, sentence, "", page_refs(source_id, pages), sentence=sentence, keys=_keys(keys))


def _whole(value: float) -> str:
    return f"{int(value)}"


def _percent(text: str, words: Words) -> Number:
    return figures.numbers_in(f"{text}%", (), (), words.max_number_chars)[0]


class Figures:
    """The figures facts of one paper: the numbers of its sentences and its thresholds are read once."""

    def __init__(self, paper: Paper, words: Words) -> None:
        self.paper, self.words = paper, words
        self._thresholds: list[Source] | None = None
        # A text longer than articles_max_sentence_chars is a dump of a table or a list, not a sentence: it is not read.
        self.sentences = [item for item in paper.sentences if len(item.text) <= words.max_sentence_chars]
        self._position = {id(sentence): at for at, sentence in enumerate(self.sentences)}

    # ----- the paper's numbers
    def _numbers(self, text: str) -> list[Number]:
        return printed_numbers(text, self.words)

    def _plain_words(self, text: str) -> frozenset[str]:
        """The words of a text without the stop words and the digits, and without the unit of each number that has one
        (the words directly after it, "9 minutes"): a unit word that stands elsewhere ("min. width") is a word like the
        others."""
        return frozenset(word for word in self.words.toks(without_units(text, self.words)) if not word.isdigit())

    def thresholds(self) -> list[Source]:
        """The limits of the paper, with the text they stand in: those of a normative sentence (must, should ...; no
        caption, no description of what was observed) and of a row of a table that starts with a code (a general
        checklist or indicator shape: "K-3", "R-12", "4.1.2"). A table row is no prose: its periods ("min. hook 2.30 kg")
        do not end a phrase."""
        if self._thresholds is None:
            texts = [(item.text, item.page) for item in self.sentences
                     if has_phrase(item.text, self.words.normative)]
            texts += [(" ".join([row.label, *(cell.text for cell in row.cells)]).replace(". ", " "), table.page)
                      for table in self.paper.tables for row in table.rows if split_code(row.label)[0]]
            labels = {passages.fold(word) for word in self.words.captions}
            found: list[Source] = []
            for text, page in texts:
                tokens = passages.fold(text).split()
                if len(tokens) >= 2 and tokens[0].strip(".:") in labels and any(c.isdigit() for c in tokens[1]):
                    continue  # a caption states no requirement
                limits = figures.thresholds_in(text, self.words.threshold_words(), self.words.units,
                                               self.words.threshold_gap, self.words.max_number_chars)
                if limits:
                    plain = self._plain_words(split_code(text)[1])      # the number of a code ("Z-9") has no unit
                    found += [Source(text, page, threshold, plain) for threshold in limits]
            self._thresholds = found
        return self._thresholds

    def _wholes(self, hits: Sequence[Sentence], numbers: Sequence[Number], limit: int) -> list[float]:
        """Whole numbers (not years, not small): the part's own, those of the sentences that print the percents, then
        those of the other sentences of the same page (an HTML text has one page)."""
        sentences = self.sentences
        pages = {hit.page for hit in hits}
        close = [self._position[id(hit)] for hit in hits]
        placed = set(close)
        close += [at for at, sentence in enumerate(sentences) if sentence.page in pages and at not in placed]
        wholes: list[float] = []
        pool = [number for number in numbers if not number.percent]
        pool += [n for at in close for n in self._numbers(sentences[at].text) if not n.percent]
        for number in pool:
            if len(wholes) >= limit:
                break
            if (number.decimals == 0 and number.high is None and number.value >= self.words.min_whole
                    and number.value not in wholes):
                wholes.append(number.value)
        return wholes

    # ----- the branches
    def _consistent(self, part: str, numbers: list[Number]) -> list[Fact]:
        """A count that gives every percent of the part that the paper prints, over the wholes it prints beside them; only
        for a part with a word of consistency (consistent, fits, matches ...)."""
        words, sentences = self.words, self.sentences
        if not has_phrase(part, words.consistent):
            return []
        percents: list[Number] = []
        seen: set[str] = set()
        for number in numbers:
            if number.percent and number.high is None and bare(number) not in seen:
                seen.add(bare(number))
                percents.append(number)
        percents = [item for item in percents if passages.sentences_with([bare(item)], sentences)]
        if not 2 <= len(percents) <= words.consistent_max_percents:
            return []
        hits = [hit for item in percents for hit in passages.sentences_with([bare(item)], sentences)]
        wholes = self._wholes(hits, numbers, words.wholes_max if len(percents) == 2 else words.wholes_many)
        if len(wholes) < len(percents):
            return []
        pages = [hit.page for hit in hits]
        shown = ", ".join(f"{bare(item)}%" for item in percents)
        found = figures.consistent_counts(percents, wholes, min(words.consistent_max_count, int(max(wholes))))
        source_id = self.paper.source.source_id
        if not found:
            sentence = f"No count fits {shown} over the whole numbers {', '.join(_whole(w) for w in wholes)} of the text."
            return [_fact("a count that fits the printed percents", sentence, pages, source_id, ["No count"])]
        every = "both" if len(percents) == 2 else "all"
        pieces = [f"{count} fits {every}: " + ", ".join(
            f"{count}/{_whole(whole)} = {bare(item)}%" for item, whole in zip(percents, picks))
            for count, picks in found[:words.consistent_show]]
        first_count, first_wholes = found[0]
        sentence = "; ".join(pieces) + "."
        return [_fact("a count that fits the printed percents", sentence, pages, source_id,
                      [str(first_count), *(_whole(w) for w in first_wholes)])]

    def _pairs(self, text: str, numbers: list[Number]) -> list[tuple[Number, Number]]:
        """The pairs (count a, whole b) the part writes close together ("12 of 40", "12 out of 40"): both whole and without
        a unit, a below b, and "of" between them ("between 12 and 40 sites" is no pair). With a percent between them
        ("12 items ... "25%" of the 40 total") the words between may be more."""
        counts = [n for n in numbers if not n.percent and n.decimals == 0 and n.high is None and n.unit is None]
        percent_ends = [(n.start, n.end) for n in numbers if n.percent]      # in reading order
        found = []
        for first, second in zip(counts, counts[1:]):
            if len(found) >= self.words.pair_facts:
                break
            between = text[first.end:second.start]
            at = bisect_left(percent_ends, (first.end, 0))
            percent = at < len(percent_ends) and percent_ends[at][1] <= second.start
            for number in reversed(figures.numbers_in(between, (), ())):
                between = between[:number.start] + between[number.end:]
            gap = self.words.pair_gap if percent else self.words.threshold_gap
            if (first.value < second.value and len(between.split()) <= gap and not re.search(r"[.;:!?]", between)
                    and re.search(r"(?<!\w)of(?!\w)", between, re.IGNORECASE)):
                found.append((first, second))
        return found

    def _share_text(self, count: float, whole: float, printed_percent: Number | None) -> tuple[str, list[str]]:
        share = figures.share(count, whole)
        text = f"{_whole(count)} of {_whole(whole)} is {share}%"
        keys = [share, _whole(count), _whole(whole)]
        if printed_percent is not None:
            about = figures.implied_count(printed_percent, whole)
            text += f"; the printed {bare(printed_percent)}% would be about {about} of {_whole(whole)}"
            keys.append(str(about))
        return text, keys

    def _shares(self, part: str, numbers: list[Number]) -> list[Fact]:
        sentences, source_id = self.sentences, self.paper.source.source_id
        percents = [n for n in numbers if n.percent and n.high is None]
        printed_percent = percents[0] if percents else None
        found = []
        pairs = self._pairs(part, numbers)
        for count, whole in pairs:
            text, keys = self._share_text(count.value, whole.value, printed_percent)
            pages = [hit.page for hit in passages.sentences_with([bare(whole)], sentences)[:2]]
            found.append(_fact("the share of a count in its whole", text + ".", pages, source_id, keys))
        if pairs:
            return found
        wholes = {bare(n): n for n in numbers if not n.percent and n.decimals == 0 and n.high is None}
        for whole in list(wholes.values())[:self.words.max_quantities]:
            for sentence in passages.sentences_with([bare(whole)], sentences):
                match = next((m for m in _COUNT_AND_PERCENT.finditer(sentence.text)
                              if max(len(m.group(1)), len(m.group(2))) <= self.words.max_number_chars
                              and float(m.group(1).replace(",", "")) < whole.value), None)
                if match is None:
                    continue
                count = float(match.group(1).replace(",", ""))
                text, keys = self._share_text(count, whole.value, _percent(match.group(2), self.words))
                where = _where(sentence.page, sentence.text, self.words.quote_words)
                found.append(_fact("the share of a printed count in a named whole",
                                   f"{text} (the count is printed in {where}).", [sentence.page], source_id, keys))
                break
        return found[:self.words.pair_facts]

    def _requirements(self, part: str, numbers: list[Number]) -> list[Fact]:
        """Every quantity with a unit checked against a limit of the paper of the same unit (a sentence that is no caption,
        a row of a table): the one whose text shares most words with the clause of the part around the quantity. A limit
        serves one quantity only: a quantity for which no unused limit of its unit shares a word gets no comparison.
        One fact for all of them, with the id of each requirement."""
        pairs = []
        quantities = [(place, n) for place, n in enumerate(numbers) if n.unit is not None and not n.percent]
        for place, number in quantities[:self.words.max_quantities]:
            wanted = self._plain_words(self._clause(part, number))
            for source in self.thresholds():
                if self.words.canon(source.threshold.unit) != self.words.canon(number.unit):
                    continue
                shared = len(wanted & source.words)
                if shared:
                    pairs.append((-shared, place, len(pairs), source))
        chosen: dict[int, Source] = {}
        for _, place, _, source in sorted(pairs, key=lambda row: row[:3]):
            if place not in chosen and not any(source is other for other in chosen.values()):
                chosen[place] = source
        pieces, keys, pages = [], [], []
        for place in sorted(chosen):
            number, source = numbers[place], chosen[place]
            verdict = "meets" if figures.meets(number.value, source.threshold) else "does not meet"
            ident = split_code(source.text)[0] or (found.group(0) if (found := _IDENT.search(source.text)) else "")
            where = _where(source.page, source.text, self.words.quote_words)
            pieces.append(f"{number.text} against \"{source.threshold.text}\" "
                          f"({ident + ', ' if ident else ''}{where}): {verdict}")
            keys += _CORE.findall(source.threshold.text)[-1:]
            pages.append(source.page)
        if not pieces:
            return []
        return [_fact("quantities checked against requirements", "; ".join(pieces) + ".", pages,
                      self.paper.source.source_id, keys)]

    @staticmethod
    def _clause(part: str, number: Number) -> str:
        """The stretch of the part between the punctuation marks around a number; the whole part when it is empty."""
        mark = re.compile(r"[,;:?!]|\.(?=\s|$)")
        low, high = max(0, number.start - _CLAUSE_CHARS), number.end + _CLAUSE_CHARS     # a clause is short
        start = max((m.end() for m in mark.finditer(part, low, number.start)), default=low)
        stop = next((m.start() for m in mark.finditer(part, number.end, high)), min(len(part), high))
        return part[start:stop] or part[low:high]

    def _complement(self, part: str, numbers: list[Number]) -> list[Fact]:
        """100 minus the one share the part prints and the paper prints too, when the part asks for the complement."""
        percents = [n for n in numbers if n.percent and n.high is None and 0 <= n.value <= 100]
        if len(percents) != 1 or not has_phrase(part, self.words.complement):
            return []
        hits = passages.sentences_with([bare(percents[0])], self.sentences)
        if not hits:
            return []
        comp = figures.complement(percents[0])
        text = f"100 minus {bare(percents[0])}% is {comp.text}."
        return [_fact("100 minus a share", text, [hits[0].page], self.paper.source.source_id, [comp.text.rstrip("%")])]

    def facts(self, part: str) -> list[Fact]:
        """The facts of a part: the computations the part asks; none when it prints no number."""
        numbers = printed_numbers(part, self.words)
        if not numbers:
            return []
        found = self._consistent(part, numbers)
        found += self._shares(part, numbers)
        found += self._requirements(part, numbers)
        return found or self._complement(part, numbers)
