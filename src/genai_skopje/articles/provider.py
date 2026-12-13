"""The articles family (1.12.2026, experiment): the provider of scientific articles (PDF and HTML) for the generic part
(families/). It recognises a question whose Context cites a work (surname and year) that one of the question's own
sources is, reads that paper, and gives the facts of its three kinds (articles/menu.py); the model only writes.
A question none of whose parts has a sure fact is not recognised (no fact rather than a wrong one)."""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.articles.menu import ArticleMenu
from genai_skopje.articles.paper import Citation, PaperError, PaperLimits, citations, cites, open_paper, read_front
from genai_skopje.dataset import Question, Source
from genai_skopje.families.parts import split_parts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.retrieval.guides import Guide

_SUFFIXES = (".pdf", ".html", ".htm")


def _candidates(question: Question, sources: Mapping[str, Source], data_dir: Path, limits: PaperLimits,
                found: Sequence[Citation], author_chars: int) -> list[Source]:
    """The question's own PDF and HTML sources whose front page cites one of the works (no other source is read), the
    one that matches most of the context's citations first, then the PDFs, then the order of the question."""
    candidates = []
    for source_id in dict.fromkeys(question.source_ids):
        source = sources.get(source_id)
        if source is None or not source.file.lower().endswith(_SUFFIXES):
            continue
        try:
            front = read_front(source, data_dir, limits)
        except PaperError:
            continue
        matched = sum(cites(front, citation, author_chars) for citation in found)
        if matched:
            candidates.append((-matched, not source.file.lower().endswith(".pdf"), len(candidates), source))
    return [item[3] for item in sorted(candidates, key=lambda item: item[:3])]


class ArticlesProvider:
    name = "articles"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_articles

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None) -> ArticleMenu:
        cfg = settings.answering
        found = citations(question.context)
        if not found:
            raise NotRecognized("no_citation")
        limits = PaperLimits(max_bytes=cfg.articles_max_bytes, max_pages=cfg.articles_max_pages,
                             max_text_chars=cfg.articles_max_text_chars, block_bytes=settings.readers.hash_block_bytes,
                             end_headings=cfg.articles_end_headings)
        try:
            candidates = _candidates(question, sources, data_dir, limits, found, cfg.articles_author_chars)
            if not candidates:
                raise NotRecognized("no_cited_paper")
            source = candidates[0]
            try:
                paper = open_paper(source, data_dir, limits, cache_dir)
            except PaperError:
                raise NotRecognized("unreadable") from None
            menu = ArticleMenu(paper, question.question, cfg, source)
            parts = split_parts(question.question, cfg.family_parts_max, cfg.family_abbreviations) or [question.question]
            if not any(menu.sure_kinds(part) for part in parts):
                # No fact rather than a wrong one: a question none of whose parts has a sure fact goes to the old path.
                raise NotRecognized("no_sure_facts")
            return menu
        except NotRecognized:
            raise
        except Exception:  # a paper that breaks the reader is no paper of this family; the question goes on
            raise NotRecognized("unreadable") from None
