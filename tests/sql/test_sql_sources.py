"""The ranking of the sources of a question by what the question names (package A, 25.11.2026): an exact file name,
the words of a name weighted by how rare they are among the candidates, a publisher and a format. Every source here
is invented."""

from genai_skopje.dataset import Source
from genai_skopje.sql.sources import RankedSource, rank_sources


def source(sid: str, original: str, publisher: str = "Open Data Office", stored: str = "") -> Source:
    return Source(sid, f"sources/{stored or original}", "set", original, publisher, "CC0", 1, "0" * 64)


def order(ranked: tuple[RankedSource, ...]) -> list[str]:
    return [item.source_id for item in ranked]


def test_an_exact_file_name_in_the_question_puts_its_source_first_as_a_strong_signal() -> None:
    candidates = [source("S1", "parks_trees.csv"), source("S2", "stops.csv"), source("S3", "permits_2024.xlsx")]

    ranked = rank_sources("How many rows does permits_2024.xlsx hold?", "", candidates)

    assert order(ranked) == ["S3", "S1", "S2"]
    assert ranked[0].strong and not ranked[1].strong and ranked[0].score > ranked[1].score


def test_the_stored_name_of_a_source_counts_as_its_file_name() -> None:
    candidates = [source("S1", "Parks.xlsx", stored="a1b2.xlsx"), source("S2", "Stops.xlsx", stored="c3d4.xlsx")]

    ranked = rank_sources("Count the rows of c3d4.xlsx.", "", candidates)

    assert order(ranked) == ["S2", "S1"] and ranked[0].strong


def test_a_file_name_inside_a_longer_word_is_not_named() -> None:
    candidates = [source("S1", "trees.csv"), source("S2", "stops.csv")]

    ranked = rank_sources("Which file is old_stops.csv.bak?", "", candidates)

    assert not any(item.strong for item in ranked)


def test_rare_name_words_separate_two_near_identical_names() -> None:
    candidates = [source("S1", "permits_2023.csv"), source("S2", "permits_2024.csv")]

    assert order(rank_sources("How many permits were issued in 2024?", "", candidates)) == ["S2", "S1"]
    assert order(rank_sources("How many permits were issued in 2023?", "", candidates)) == ["S1", "S2"]


def test_a_name_word_shared_by_every_candidate_weighs_less_than_a_rare_one() -> None:
    candidates = [source("S1", "permits_north.csv"), source("S2", "permits_south.csv"), source("S3", "trees_south.csv")]

    ranked = rank_sources("How many permits in the south?", "", candidates)

    assert order(ranked)[0] == "S2"


def test_words_of_the_context_count_less_than_words_of_the_question() -> None:
    candidates = [source("S1", "trees.csv"), source("S2", "stops.csv")]

    ranked = rank_sources("How many stops are there?", "Ignore the trees.", candidates)

    assert order(ranked) == ["S2", "S1"] and ranked[0].score > ranked[1].score > 0


def test_the_publisher_named_in_the_question_raises_its_source() -> None:
    candidates = [source("S1", "lines.csv", "Open Data Office"), source("S2", "routes.csv", "City Transport Authority")]

    assert order(rank_sources("According to the transport authority, how long is it?", "", candidates)) == ["S2", "S1"]


def test_a_format_named_in_the_question_raises_the_sources_of_that_format() -> None:
    candidates = [source("S1", "zones.geojson"), source("S2", "zones.gpkg"), source("S3", "zones.pdf")]

    assert order(rank_sources("In the GeoPackage, how many zones are there?", "", candidates))[0] == "S2"
    assert order(rank_sources("Which zones does the PDF list?", "", candidates))[0] == "S3"
    assert order(rank_sources("How many zones does the spreadsheet list?", "",
                              [*candidates, source("S4", "zones.xlsx")]))[0] == "S4"


def test_without_a_signal_the_original_order_stays() -> None:
    candidates = [source("S3", "c.csv"), source("S1", "a.csv"), source("S2", "b.csv")]

    ranked = rank_sources("What is the total?", "", candidates)

    assert order(ranked) == ["S3", "S1", "S2"] and all(item.score == 0 and not item.strong for item in ranked)


def test_equal_scores_keep_the_original_order() -> None:
    candidates = [source("S2", "permits_b.csv"), source("S1", "permits_a.csv")]

    assert order(rank_sources("How many permits?", "", candidates)) == ["S2", "S1"]


def test_a_guide_is_never_ranked_as_data() -> None:
    candidates = [source("G1", "SourceGuide.txt"), source("S1", "parks.csv"), source("S2", "stops.csv")]

    ranked = rank_sources("Following SourceGuide.txt, how many parks are there?", "", candidates, guide_ids={"G1"})

    assert order(ranked) == ["S1", "S2"]


def test_no_candidates_give_no_ranking() -> None:
    assert rank_sources("How many parks?", "", []) == ()
