"""retrieve(): the lists of every source of the question fused by reciprocal rank, each hit cited by its own source
(package V1 plan, 15.11.2026)."""

from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Question, load_manifest
from genai_skopje.locators import Key, Row
from genai_skopje.retrieval import store as store_module
from genai_skopje.retrieval.rank import retrieve
from genai_skopje.retrieval.store import IndexStore, SourceProblem
from genai_skopje.tools.config import load_tool_settings
from retrievalfixtures import DEFAULTS, data_folder, settings

READERS = load_reader_settings()
TOOLS = load_tool_settings()
TREES = (b"reference,species,remark\nTPO451,Oak,plain\nTPO452,Ash,plain\nTPO453,Quercus robur,plain\n"
         b"TPO454,Elm,made confirmed tree near the school\n")


def ask(data: Path, text: str, source_ids: list[str], **changes: object):
    question = Question("q1", "case", "domain", text, "", tuple(source_ids))
    with IndexStore(data, READERS, settings(**changes), None, TOOLS) as store:
        return retrieve(question, load_manifest(data), data, store=store, settings=settings(**changes))


def citations(result) -> list[str]:
    return [hit.citation for hit in result.hits]


def test_an_exact_value_comes_before_bm25_with_the_default_weights(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})
    text = "Where was the Quercus robur tree made, confirmed near the school?"

    result = ask(data, text, ["SRC_t"])

    assert citations(result)[:2] == ["trees.csv, species=Quercus robur", "trees.csv, row 4"]
    top = result.hits[0].parts
    assert (top.exact_rank, top.bm25_rank, top.id_rank, top.mentioned_file, top.scanned) == (1, 2, None, False,
                                                                                               False)
    assert top.rrf == pytest.approx(3.0 / 61 + 1.0 / 62) and result.hits[0].score == top.rrf
    assert ask(data, text, ["SRC_t"], weight_exact=0.0).hits[0].citation == "trees.csv, row 4"


def test_a_hit_in_a_file_the_question_names_goes_up(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_a": ("first.csv", TREES), "SRC_b": ("second.csv", TREES.replace(b"a", b"a"))})

    plain = ask(data, "Which tree is near the school?", ["SRC_a", "SRC_b"])
    named = ask(data, "Which tree in second.csv is near the school?", ["SRC_a", "SRC_b"])

    assert [h.source_id for h in plain.hits[:2]] == ["SRC_a", "SRC_b"]
    assert [h.source_id for h in named.hits[:2]] == ["SRC_b", "SRC_a"]
    assert named.hits[0].parts.mentioned_file and not named.hits[1].parts.mentioned_file
    assert named.hits[0].score == pytest.approx(named.hits[1].score + 1.0 / 61)


def test_a_key_like_field_is_cited_by_its_key(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})

    hit = ask(data, "When was TPO453 made?", ["SRC_t"]).hits[0]

    assert hit.citation == "trees.csv, reference=TPO453" and hit.locator == Key("reference", "TPO453")
    assert hit.chunk.piece.locator == Row(3) and hit.matched == ("tpo453",)
    assert hit.parts.id_rank == 1


def test_another_field_is_cited_by_its_row(tmp_path: Path) -> None:
    rows = "".join(f"P{n},{'Centar' if n == 12 else 'Aerodrom'}\n" for n in range(1, 21))
    data = data_folder(tmp_path, {"SRC_p": ("plots.csv", ("plot,zone\n" + rows).encode())})

    assert citations(ask(data, "Which plot is in Centar?", ["SRC_p"]))[0] == "plots.csv, row 12"


def test_a_key_that_cannot_be_written_is_cited_by_its_row(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES.replace(b"reference", b"ref|id", 1))})

    assert citations(ask(data, "When was TPO453 made?", ["SRC_t"]))[0] == "trees.csv, row 3"


def test_a_key_value_that_repeats_is_cited_by_its_row(tmp_path: Path) -> None:
    rows = "".join(f"K{n}\n" for n in range(1, 41)) + "K7\n"
    data = data_folder(tmp_path, {"SRC_k": ("keys.csv", ("reference\n" + rows).encode())})

    assert citations(ask(data, "Where is K7?", ["SRC_k"]))[:2] == ["keys.csv, row 7", "keys.csv, row 41"]


@pytest.mark.parametrize("top_k, hits", [(5, 5), (4, 4)])
def test_at_most_top_k_hits_are_returned(tmp_path: Path, top_k: int, hits: int) -> None:
    rows = "".join(f"T{n},oak tree\n" for n in range(1, 6))
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", ("reference,remark\n" + rows).encode())})

    assert len(ask(data, "Which oak?", ["SRC_t"], top_k=top_k).hits) == hits


def test_a_source_outside_the_question_is_never_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES), "SRC_o": ("other.csv", TREES)})
    opened: list[str] = []
    reader_of = store_module.reader_of
    monkeypatch.setattr(store_module, "reader_of", lambda d, s, r: opened.append(s.source_id) or reader_of(d, s, r))

    result = ask(data, "When was TPO453 made?", ["SRC_t", "SRC_t"])

    assert opened == ["SRC_t"] and {hit.source_id for hit in result.hits} == {"SRC_t"}


def test_when_no_source_can_be_read_there_are_no_hits_only_problems(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_p": ("plan.tif", b"II*\x00" + bytes(8)), "SRC_j": ("b.json", b'{"a": ')})

    result = ask(data, "What is the plan?", ["SRC_p", "SRC_j"])

    assert result.hits == () and result.maps == ()
    assert result.problems == (SourceProblem("SRC_p", "damaged"), SourceProblem("SRC_j", "damaged"))
    assert result.question_id == "q1" and result.seconds >= 0


def test_the_maps_cover_every_indexed_source(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES), "SRC_n": ("notes.txt", b"Plain words.\n"),
                                  "SRC_p": ("plan.tif", b"II*\x00" + bytes(8))})

    result = ask(data, "Nothing matches zzz", ["SRC_t", "SRC_n", "SRC_p"])

    assert [(m.source_id, m.file, m.reader, m.pieces, m.full) for m in result.maps] == [
        ("SRC_t", "trees.csv", "table", 5, True), ("SRC_n", "notes.txt", "text", 1, True)]
    assert [c.name for c in result.maps[0].columns] == ["reference", "species", "remark"]
    assert result.maps[1].columns == () and result.hits == ()


def test_each_hit_keeps_the_source_id_and_file_of_its_own_source(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_a": ("trees.csv", TREES), "SRC_b": ("trees.csv", TREES)})

    result = ask(data, "When was TPO453 made?", ["SRC_b", "SRC_a"])

    assert [(h.source_id, h.citation) for h in result.hits[:2]] == [("SRC_b", "trees.csv, reference=TPO453"),
                                                                     ("SRC_a", "trees.csv, reference=TPO453")]
    assert result.hits[0].score == result.hits[1].score


def test_a_tie_goes_to_the_hit_with_more_words_of_the_question(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_x": ("x.csv", b"reference\nTPO453\n"),
                                  "SRC_y": ("y.csv", b"reference,remark\nTPO453,oak\n")})

    result = ask(data, "TPO453 oak?", ["SRC_x", "SRC_y"])

    assert result.hits[0].score == pytest.approx(result.hits[1].score)
    assert [(h.source_id, h.parts.terms_matched) for h in result.hits[:2]] == [("SRC_y", 2), ("SRC_x", 1)]


def test_a_list_with_weight_0_adds_no_candidates(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})

    result = ask(data, "When was TPO453 made?", ["SRC_t"], weight_exact=0.0, weight_bm25=0.0)

    assert citations(result) == ["trees.csv, row 3"] and result.hits[0].parts.exact_rank is None


def test_another_data_folder_than_the_stores_is_refused(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})
    question = Question("q1", "case", "domain", "x", "", ("SRC_t",))

    with IndexStore(data, READERS, DEFAULTS, None, TOOLS) as store, pytest.raises(ValueError, match="data folder"):
        retrieve(question, load_manifest(data), tmp_path, store=store, settings=DEFAULTS)


def test_the_id_list_with_weight_0_adds_no_candidates(tmp_path: Path) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})

    result = ask(data, "When was TPO453 made?", ["SRC_t"], weight_id=0.0)

    assert all(hit.parts.id_rank is None for hit in result.hits) and result.hits[0].parts.exact_rank == 1


def test_a_scanned_piece_of_a_large_source_ranks_in_the_id_list(tmp_path: Path) -> None:
    rows = "".join(f"R{n},{'see AB-6' if n == 6 else 'nothing'}\n" for n in range(1, 11))
    data = data_folder(tmp_path, {"SRC_l": ("large.csv", ("reference,remark\n" + rows).encode())})

    result = ask(data, "Which row mentions AB-6?", ["SRC_l"], full_index_max_pieces=3, scan_on_miss=True)

    assert result.maps[0].full is False
    assert [(h.citation, h.parts.id_rank, h.parts.scanned) for h in result.hits] == [("large.csv, row 6", 1, True)]


def test_a_relative_path_to_the_stores_data_folder_is_the_same_folder(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    data = data_folder(tmp_path, {"SRC_t": ("trees.csv", TREES)})
    monkeypatch.chdir(tmp_path)
    question = Question("q1", "case", "domain", "When was TPO453 made?", "", ("SRC_t",))

    with IndexStore(data, READERS, DEFAULTS, None, TOOLS) as store:
        result = retrieve(question, load_manifest(data), Path("data"), store=store, settings=DEFAULTS)

    assert result.hits[0].citation == "trees.csv, reference=TPO453"
