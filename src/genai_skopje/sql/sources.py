"""The ranking of the sources of a question by what the question names (package A, 25.11.2026), without any model.

Signals, strongest first: the exact file name of a source (its original name or the name it is stored under) in the
question or its Context; the words of a name, each weighted by how rare it is among the candidates (so that two near
identical names are told apart by the word in which they differ); the words of a publisher; a format word (GTFS,
NeTEx, IFC, CityGML, workbook or sheet, GeoPackage, GeoJSON, LAS, GeoTIFF, PDF, HTML) and the sources in that format.
Words of the Context count half. Guides are never ranked as data. Equal scores keep the order of the question.
"""

import math
import re
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from genai_skopje.dataset import Source
from genai_skopje.sql.linking import tokenize_linking

# The score of an exact file name, above any sum of word signals of an ordinary question.
_NAMED_SCORE = 10.0
_CONTEXT_WEIGHT = 0.5
_PUBLISHER_WEIGHT = 0.5
_FORMAT_WEIGHT = 1.0
_WORKBOOK = (".xlsx", ".xlsm", ".xls", ".ods")
# A format word of a question and the file suffixes of that format.
_FORMATS = {"gtfs": (".zip",), "netex": (".zip", ".xml"), "ifc": (".ifc",), "citygml": (".gml", ".citygml"),
            "workbook": _WORKBOOK, "sheet": _WORKBOOK, "spreadsheet": _WORKBOOK, "excel": _WORKBOOK,
            "geopackage": (".gpkg",), "gpkg": (".gpkg",), "geojson": (".geojson",), "las": (".las", ".laz"),
            "laz": (".laz",), "lidar": (".las", ".laz"), "geotiff": (".tif", ".tiff"), "pdf": (".pdf",),
            "html": (".html", ".htm")}
_WORD_RE = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class RankedSource:
    source_id: str
    score: float
    # The question names the file exactly.
    strong: bool


def _names(source: Source) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for name in (source.original_file, PurePosixPath(source.file).name) if name))


def _named(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w.\-]){re.escape(name.lower())}(?![\w\-]|\.\w)", text) is not None


def _weights(question: str, context: str) -> dict[str, float]:
    weights = dict.fromkeys(tokenize_linking(context), _CONTEXT_WEIGHT)
    weights.update(dict.fromkeys(tokenize_linking(question), 1.0))
    return weights


def _idf(df: int, total: int) -> float:
    return math.log((total + 1) / df)


def _token_score(tokens: Sequence[set[str]], weights: dict[str, float]) -> list[float]:
    df: dict[str, int] = {}
    for found in tokens:
        for token in found:
            df[token] = df.get(token, 0) + 1
    return [sum(weights[t] * _idf(df[t], len(tokens)) for t in found if t in weights) for found in tokens]


def rank_sources(question: str, context: str, candidates: Sequence[Source], *,
                 guide_ids: Collection[str] = ()) -> tuple[RankedSource, ...]:
    """The data sources among `candidates`, best named first; the guides of `guide_ids` are left out."""
    data = [source for source in candidates if source.source_id not in guide_ids]
    if not data:
        return ()
    text = f"{question}\n{context}".lower()
    weights = _weights(question, context)
    names = [set(tokenize_linking(" ".join(PurePosixPath(n).stem for n in _names(s)))) for s in data]
    publishers = [set(tokenize_linking(source.publisher)) for source in data]
    name_scores = _token_score(names, weights)
    publisher_scores = _token_score(publishers, weights)
    suffixes = [{PurePosixPath(n).suffix.lower() for n in _names(source)} for source in data]
    asked = {suffix for word in _WORD_RE.findall(text) for suffix in _FORMATS.get(word, ())}
    in_format = [bool(found & asked) for found in suffixes]
    format_df = sum(in_format)
    ranked = []
    for index, source in enumerate(data):
        strong = any(_named(name, text) for name in _names(source))
        score = (name_scores[index] + _PUBLISHER_WEIGHT * publisher_scores[index]
                 + (_FORMAT_WEIGHT * _idf(format_df, len(data)) if in_format[index] else 0.0)
                 + (_NAMED_SCORE if strong else 0.0))
        ranked.append((-round(score, 6), index, RankedSource(source.source_id, round(score, 6), strong)))
    return tuple(item for _, _, item in sorted(ranked, key=lambda entry: entry[:2]))
