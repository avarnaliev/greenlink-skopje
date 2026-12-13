"""The `passage` kind: the sentences of the paper that bear on a part, with their pages. The best sentence is joined with
the next best ones that add a number or a word of the part (an answer often spans two sentences); the sentences that
hold the numbers the part prints come first. The passage is sure only when its best sentence prints a number of the part
(as a whole token; no year, no citation; a decimal, a percent or a whole number of at least passage_min_integer with a
cue of quantity, since a small number is often a label); then its first fact is that sentence alone. No fact of the
passage has keys: it is there for the model to read, and the value guard never adds it to an answer."""

import re

from genai_skopje.articles import passages
from genai_skopje.articles.figures import Number
from genai_skopje.articles.paper import Paper, Sentence
from genai_skopje.articles.words import Words, bare, has_phrase, page_refs, printed_numbers
from genai_skopje.gtfs.facts import Fact

TOPIC = "articles"
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")


def _plain(text: str) -> str:
    return passages.fold(text).strip(" .:")


def candidate_sentences(paper: Paper, words: Words) -> list[Sentence]:
    """The sentences that may answer: not a table caption, not a figure or table label, and not a short line without a
    digit (words.min_words)."""
    captions = {_plain(table.caption) for table in paper.tables if table.caption}
    labels = {passages.fold(word) for word in words.captions}
    found = []
    for sentence in paper.sentences:
        if len(sentence.text) > words.max_sentence_chars:
            continue
        tokens = passages.fold(sentence.text).split()
        if _plain(sentence.text) in captions:
            continue
        if len(tokens) >= 2 and tokens[0].strip(".:") in labels and any(c.isdigit() for c in tokens[1]):
            continue
        if len(tokens) < words.min_words and not any(c.isdigit() for c in sentence.text):
            continue
        found.append(sentence)
    return found


def ranked_sentences(sentences: list[Sentence], part: str, words: Words, question: str) -> list[Sentence]:
    """The sentences that best match the part, with the rest of the question counting words.question_weight as much.
    A part that asks a quantity (how many, what share ...) boosts a sentence with a digit, a part that asks a date
    boosts one with a month or a year."""
    pool = max(words.passage_sentences * 3, 24)
    found = dict(passages.best_sentences(part, sentences, words.stop, pool, question, words.question_weight,
                                         words.numbers, words.bm25_b, words.max_token_chars))
    months = {passages.fold(month) for month in words.months}
    asks_quantity, asks_date = has_phrase(part, words.quantity), has_phrase(part, words.dates)
    for item in list(found):
        if asks_quantity and any(c.isdigit() for c in item.text):
            found[item] += words.digit_boost
        if asks_date and (_YEAR.search(item.text) or months & set(re.findall(r"[a-z]+", passages.fold(item.text)))):
            found[item] += words.date_boost
    return [item for item, _ in sorted(found.items(), key=lambda row: -row[1])]


def _joined(group: list[Sentence]) -> str:
    text, page = "", None
    for item in group:
        body = " ".join(item.text.split())
        if item.page != page and item.page >= 1:
            body = f"p. {item.page}: {body}"
        text = f"{text} {body}".strip()
        page = item.page
    return text


_BEFORE_OF = re.compile(r"\d[\d,.]*\s+(?:out\s+)?of\s*$", re.IGNORECASE)
_AFTER_OF = re.compile(r"\s+(?:out\s+)?of\s+\d", re.IGNORECASE)


def _firm(number: Number, part: str, words: Words) -> bool:
    """Whether a number of the part is one a sentence can be sure about: a decimal or a percent, or a whole number of at
    least words.passage_min_integer with a cue of quantity right next to it (a unit, a thousands separator, "N of M").
    A bare whole number is often a label ("site 25", "ward 40")."""
    if number.decimals or number.percent:
        return True
    if number.value < words.passage_min_integer:
        return False
    return (number.unit is not None or "," in number.text or _AFTER_OF.match(part, number.end) is not None
            or _BEFORE_OF.search(part[max(0, number.start - 24):number.start]) is not None)


Plan = tuple[list[Sentence], list[Sentence], bool]


def plan_passage(paper: Paper, part: str, words: Words, question: str,
                 sentences: list[Sentence] | None) -> Plan:
    """The sentences in the order of their fit, the group of the best one with those joined to it, and whether the
    passage is sure (the best sentence prints a number of the part that a sentence can be sure about)."""
    sentences = paper.sentences if sentences is None else sentences
    numbers = printed_numbers(part, words)
    own = {bare(item) for item in numbers}
    chosen: list[Sentence] = []
    if numbers:
        searched = list(dict.fromkeys(bare(item) for item in numbers))[:words.max_quantities]
        together = passages.sentences_with(searched, sentences)
        each = [hit for item in searched for hit in passages.sentences_with([item], sentences)]
        hits = together or each
        # a sentence that prints a number of the part comes before one that holds it only as a citation ("[8]")
        printing = [hit for hit in hits if own & {bare(n) for n in printed_numbers(hit.text, words)}]
        printed_ids = {id(hit) for hit in printing}
        chosen += printing + [hit for hit in hits if id(hit) not in printed_ids]
    chosen += ranked_sentences(sentences, part, words, question)
    ordered = list(dict.fromkeys(chosen))
    if not ordered:
        return [], [], False
    # The best sentence with the next best ones that add a number or a word of the part, within the limits.
    group = [ordered[0]]
    known = {bare(item) for item in printed_numbers(ordered[0].text, words)} | own
    wanted = set(words.toks(part))
    seen = set(words.toks(ordered[0].text))
    for item in ordered[1:]:
        if len(group) > words.join:
            break
        fresh = {bare(n) for n in printed_numbers(item.text, words)} - known
        more = (set(words.toks(item.text)) & wanted) - seen
        if (fresh or more) and len(_joined([*group, item])) <= words.join_chars:
            group.append(item)
            known |= fresh
            seen |= more
    firm = {bare(item) for item in numbers if _firm(item, part, words)}
    return ordered, group, bool(firm & {bare(item) for item in printed_numbers(ordered[0].text, words)})


def passage_is_sure(paper: Paper, part: str, words: Words, question: str = "",
                    sentences: list[Sentence] | None = None, plan: Plan | None = None) -> bool:
    """Whether the passage is a sure kind for the part: its best sentence prints a number of the part that a sentence can
    be sure about, and the passage has a fact to give (articles_passage_sentences above 0). `plan` is the result of
    `plan_passage` when the caller has it."""
    ordered, _, sure = plan or plan_passage(paper, part, words, question, sentences)
    return sure and words.passage_sentences > 0 and bool(ordered)


def passage_facts(paper: Paper, part: str, words: Words, question: str = "",
                  sentences: list[Sentence] | None = None, plan: Plan | None = None) -> list[Fact]:
    ordered, group, sure = plan or plan_passage(paper, part, words, question, sentences)
    if not ordered:
        return []
    # A sure first fact is the best sentence alone; the joined group follows.
    first = [[ordered[0]], *([group] if len(group) > 1 else [])] if sure else [group]
    found = []
    for members in [*first, *([item] for item in ordered if item not in group)]:
        text = _joined(members)
        found.append(Fact(TOPIC, "a sentence of the paper", text, "",
                          page_refs(paper.source.source_id, [item.page for item in members]), sentence=text))
    return found[:words.passage_sentences]
