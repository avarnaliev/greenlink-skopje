"""The `guide_notes` kind: the sentences of the text documents of the question (a guide, a readme, notes) and the long text
fields of the catalogue (a summary) that share the rarest words with the part. Words are ranked by their inverse
document frequency over all the sentences; a sentence with none of the part's words is not given."""

import math
import re
from collections import Counter

from genai_skopje.designs.entities import Part
from genai_skopje.designs.load import Design, line_ref, pointer_ref
from genai_skopje.designs.render import fact
from genai_skopje.designs.words import Words
from genai_skopje.gtfs.facts import Fact, RowRef

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[^\W_]+")
_MIN_LETTERS = 2


_ENDINGS = (("ions", ""), ("ion", ""), ("ings", ""), ("ing", ""), ("ies", "y"), ("ied", "y"), ("ed", ""), ("es", ""),
            ("s", ""), ("e", ""))
_MIN_ROOT = 3
_MIN_LISTING = 3


def root(word: str) -> str:
    """A word cut to its root: one ending of plural, verb or noun (simulate, simulates, simulated, simulating and
    simulation share a root); a root keeps at least three letters."""
    for ending, instead in _ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= _MIN_ROOT:
            return word[:-len(ending)] + instead
    return word


def _words(text: str, stops: set[str]) -> set[str]:
    return {root(item) for item in _WORD.findall(text.lower()) if len(item) >= _MIN_LETTERS and item not in stops}


def _cut(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


def sentences(design: Design) -> list[tuple[str, str, RowRef]]:
    """(where it is said, the sentence, its place) of every sentence of the documents and the catalogue texts."""
    out: list[tuple[str, str, RowRef]] = []
    for document in design.documents:
        for number, line in enumerate(document.lines, 1):
            for piece in _SENTENCE.split(line.strip()):
                if piece.strip():
                    out.append((f"{document.name}, line {number}", piece.strip(), line_ref(document.key, number)))
    for text in design.catalogue.texts:
        for piece in _SENTENCE.split(" ".join(text.text.split())):
            if piece.strip():
                out.append(("the catalogue", piece.strip(), pointer_ref(design.catalogue.key, text.pointer)))
    return out


def _catalogue_tokens(design: Design) -> set[str]:
    """The names of the variables and the words of their descriptions, in lower case."""
    tokens: set[str] = set()
    for item in design.catalogue.variables:
        tokens.add(item.name.lower())
        tokens.update(_WORD.findall(item.description.lower()))
    return tokens


def _lists_variables(text: str, listed: set[str], w: Words) -> bool:
    """Whether most of the words of a sentence (at least `guide_listing_percent` of them) are names of variables or words
    of their descriptions: a listing the catalogue kind already gives."""
    tokens = _WORD.findall(text.lower())
    return len(tokens) >= _MIN_LISTING and 100 * sum(item in listed for item in tokens) >= w.guide_listing_percent * len(tokens)


def guide_notes(design: Design, part: Part, w: Words) -> list[Fact]:
    """The `guide_sentences` best sentences of the documents for the part, best first (a tie keeps the document order).
    These facts carry no `keys`: they quote text, and keys are for computed values."""
    stops = set(w.guide_stop_words)
    found = sentences(design)
    if not found:
        return []
    listed = _catalogue_tokens(design)
    keep = [number for number, (_, text, _) in enumerate(found) if not _lists_variables(text, listed, w)]
    found = [found[number] for number in keep]
    if not found:
        return []
    wanted = _words(part.text, stops)
    if len(wanted) < w.guide_own_words:
        # A follow-up with few words of its own is ranked by the words of the whole Question.
        wanted |= _words(part.question, stops)
    sets = [_words(text, stops) for _, text, _ in found]
    frequency = Counter(word for words in sets for word in words)
    scored = []
    for number, ((where, text, ref), words) in enumerate(zip(found, sets)):
        score = sum(math.log(1 + len(found) / frequency[word]) for word in words & wanted)
        if score > 0:
            scored.append((-score, number, where, text, ref))
    out = []
    for _, _, where, text, ref in sorted(scored)[:w.guide_sentences]:
        out.append(fact("guide sentence", f"The reading material ({where}) says: {_cut(text, w.guide_sentence_chars)}",
                        [ref]))
    return out
