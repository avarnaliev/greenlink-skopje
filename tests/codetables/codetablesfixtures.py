"""Invented files for the tests of the codetables family: a register of park benches, a table of districts, the
dictionary of the register, and two small tables of street plots. No data of the challenge."""

import hashlib
from pathlib import Path

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.codetables.anchors import build_corpus
from genai_skopje.codetables.provider import CodeTablesProvider
from genai_skopje.codetables.recognized import CodeTablesRecognized

BENCHES = (
    "KIND;SEAT_NO;WIDTH_CM;DISTRICT_NO;DISTRICT;EAST_M;NORTH_M;LAT;LON;DEPTH_M\n"
    "S;001;120;1;Riverside;100.5;200.5;41.1;21.1;12,50\n"
    "S;001;120;1;Riverside;;;;;7,25\n"
    "D;002;0;2;Old Mill;101;201;41.2;;3\n"
    "D;003;-5;2;Old Mill;102;;;21.3;\n"
    "S;004; ;3;Upper Ford;103;203;41.3;21.4;1,75\n"
    "S;005;150;3;Upper Ford;104;204;;;\n"
    "S;006;90;1;Riverside;105;205;41.4;21.5;2,50\n"
    "D;007;abc;2;Old Mill;106;;;;\n"
)
DISTRICTS = "DISTRICT_NO;DISTRICT;AREA_HA\n1;Riverside;15\n5;Old Mill;7\n3;Upper Ford;9\n"
DICTIONARY = """# Bench register

Description : A register of the park benches of the city.
Scope * Benches on public land

KIND : type of bench. S = Simple, D = Double.
Width_cm : width of the seat in centimetres.
SEAT_NO : number of the seat in the row.
DISTRICT_NO : number of the district.
Depth_m : depth of the seat, in metres, written with a decimal comma.


Riverside (1)
Upper Ford (1)
Old Mill (2)
Hilltop (4)
"""
INSPECTIONS = "STREET;PLOT;WARD;VISIT_NO\nVex;1;N;10\nVex;2;N;11\nLum;1;S;12\nLum;1;S;13\nDax;3;N;14\n"
PLOTS = "STREET;PLOT;WARD;ZONE\nVex;1;N;R\nVex;2;N;R\nLum;1;S;C\nDax;3;N;C\nDax;4;S;C\n"

FILES = {"benches.csv": BENCHES.encode(), "districts.csv": DISTRICTS.encode(), "dictionary.md": DICTIONARY.encode()}
PLOT_FILES = {"inspections.csv": INSPECTIONS.encode(), "plots.csv": PLOTS.encode()}


def write_sources(data_dir: Path, files: dict[str, bytes]) -> dict[str, Source]:
    sources = {}
    for number, (name, raw) in enumerate(files.items(), 1):
        source_id = f"S{number}"
        path = data_dir / "sources" / f"{source_id}__{name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        sources[source_id] = Source(source_id, f"sources/{source_id}__{name}", "test", name, "pub", "CC0", len(raw),
                                    hashlib.sha256(raw).hexdigest())
    return sources


def settings(**answering: object):
    return run_settings(**({"family_codetables": True, "codetables_small_table_rows": 3} | answering))


def question_of(text: str, sources: dict[str, Source], context: str = "") -> Question:
    return Question("q1", "c1", "greenery", text, context, tuple(sources))


def recognized(tmp_path: Path, text: str, files: dict[str, bytes] | None = None, context: str = "",
               **answering: object) -> CodeTablesRecognized:
    """The question over the invented files (the register, its districts and its dictionary by default), as the
    provider reads it but without its check that a sure kind gives a fact: for tests of one kind at a time."""
    sources = write_sources(tmp_path, FILES if files is None else files)
    run = settings(**answering)
    question = question_of(text, sources, context)
    return CodeTablesRecognized(build_corpus(question, sources, tmp_path, run.readers, run.answering), question, run)


def via_provider(tmp_path: Path, text: str, files: dict[str, bytes] | None = None, context: str = "",
                 **answering: object) -> CodeTablesRecognized:
    """The same through the provider: raises NotRecognized when the question is not of the family."""
    sources = write_sources(tmp_path, FILES if files is None else files)
    return CodeTablesProvider().recognize(question_of(text, sources, context), sources, tmp_path, [],
                                       settings(**answering))


def corpus_of(tmp_path: Path, files: dict[str, bytes] | None = None, **answering: object):
    sources = write_sources(tmp_path, FILES if files is None else files)
    run = settings(**answering)
    return build_corpus(question_of("x", sources), sources, tmp_path, run.readers, run.answering)


def sentences(facts) -> list[str]:
    return [fact.sentence for fact in facts]

