"""Packing (package V2, 16.11.2026): the evidence of one question for the answering model, its follow-up requests
and the evidence lines of its answer.

    packed = pack(question, result, manifest, store=store, settings=settings)
    requests, problems = parse_requests(answer_json, settings)
    packed = follow_up(question, packed, requests, store=store, settings=settings)
    citations = evidence_lines(cited, packed, settings)

Standard library only; no model is called here.
"""

from genai_skopje.packing.citations import evidence_lines, fallback_citations
from genai_skopje.packing.config import PackingSettings, load_packing_settings
from genai_skopje.packing.follow import follow_up, parse_requests
from genai_skopje.packing.model import (REQUEST_PROBLEMS, CellsRequest, Citations, Counts, Label, Packed, Request,
                                        RequestProblem, SheetRequest, SourceAlias)
from genai_skopje.packing.pack import pack
from genai_skopje.packing.tokens import estimate_tokens

__all__ = ["REQUEST_PROBLEMS", "CellsRequest", "Citations", "Counts", "Label", "Packed", "PackingSettings", "Request",
           "RequestProblem", "SheetRequest", "SourceAlias", "estimate_tokens", "evidence_lines", "fallback_citations",
           "follow_up", "load_packing_settings", "pack", "parse_requests"]
