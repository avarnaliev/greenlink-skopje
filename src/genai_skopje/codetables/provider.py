"""The codetables family (1.12.2026, experiment): questions about CSV registers and their documentation (a data dictionary,
a catalogue, small tables). It recognises the tables and documents of the question and what the question names in
them; the program computes every number and finds every definition, and a small model only words the sentence from a
small sheet of facts for each part of the question (families/by_part.py).

The heavy modules are imported when a question is recognised, so that with the flag off nothing of the family is
loaded.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from genai_skopje.answering.config import AnsweringSettings, RunSettings
from genai_skopje.dataset import Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.retrieval.guides import Guide

NO_TABLES = "no_tables"
NO_ANCHOR = "no_anchor"
NO_SURE_FACTS = "no_sure_facts"
OTHER_QUANTITY = "other_quantity"
UNSUPPORTED_SOURCE = "unsupported_source"
NO_DICTIONARY = "no_dictionary"


class CodeTablesProvider:
    name = "codetables"

    def enabled(self, settings: AnsweringSettings) -> bool:
        return settings.family_codetables

    def recognize(self, question: Question, sources: Mapping[str, Source], data_dir: Path, guides: Sequence[Guide],
                  settings: RunSettings, cache_dir: Path | None = None):
        from genai_skopje.codetables.anchors import (SUPPORTED_EXTENSIONS, build_corpus, extension_of,
                                                   has_structured_dictionary, has_words)
        from genai_skopje.codetables.recognized import CodeTablesRecognized
        # A quantity the family does not compute (a sum, an average, an extreme, an area): declined before any file is read.
        if has_words(question.question, settings.answering.codetables_decline_words):
            raise NotRecognized(OTHER_QUANTITY)
        skip = {guide.source_id for guide in guides}
        own_ids = tuple(item for item in question.source_ids if item not in skip)
        if not own_ids:
            raise NotRecognized(NO_TABLES)
        for source_id in dict.fromkeys(own_ids):
            source = sources.get(source_id)
            if source is not None and extension_of(source.original_file) not in SUPPORTED_EXTENSIONS:
                raise NotRecognized(UNSUPPORTED_SOURCE)
        own = Question(question.id, question.case_id, question.domain, question.question, question.context, own_ids)
        corpus = build_corpus(own, sources, data_dir, settings.readers, settings.answering, cache_dir)
        if not corpus.tables and not corpus.docs:
            raise NotRecognized(NO_TABLES)
        # Documents of this family must be a structured field-and-codebook dictionary; plain narrative docs or
        # metadata JSON without field definitions and code lists are declined.
        if corpus.docs and not has_structured_dictionary(corpus):
            raise NotRecognized(NO_DICTIONARY)
        found = CodeTablesRecognized(corpus, question, settings)
        cfg = settings.answering
        # Anchors and kinds come from Question alone (Context never triggers recognition).
        if not corpus.tables:
            # Docs-only questions are recognised only when the structured dictionary has a named field/code
            # or multiple code lists with a definition/scope request in the question itself.
            described = (len(corpus.lists) >= 2 and has_words(question.question, cfg.codetables_define_words))
            if not (found.whole.fields or found.whole.codes or described):
                raise NotRecognized(NO_ANCHOR)
        elif not found.whole.any() and len(corpus.tables) != 1:
            raise NotRecognized(NO_ANCHOR)
        # Recognised only when a sure kind of a part gives a fact (the facts are kept for the answer).
        if not found.has_sure_facts():
            raise NotRecognized(NO_SURE_FACTS)
        return found
