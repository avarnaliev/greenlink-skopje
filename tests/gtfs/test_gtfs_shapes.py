"""The shape of some sentences of the GTFS menu (30.11.2026): a coded field divided in one fact with its total, a date
with both counts and its services, a time with its weekday, date and 24-hour clock, a count of a file that says it
counts all rows. On the invented mini feed."""

from gtfs.test_gtfs_menu import ask


def test_a_coded_field_is_divided_in_one_fact_with_every_category_and_the_total() -> None:
    got = ask("file_counts", "How are the stops divided by location_type in stops.txt?", limit=30)
    division = [text for text in got if text.startswith("Rows of stops.txt by location_type")]
    assert division == ["Rows of stops.txt by location_type: 0 (stop or platform): 3 rows; 1 (station): 4 rows; "
                        "2 (entrance/exit): 5 rows; 3 (generic node): 2 rows; in all 14 rows."]
    assert not any(text.startswith("Stops with location_type") for text in got)


def test_an_empty_coded_value_is_shown_with_its_meaning() -> None:
    got = ask("file_counts", "How many trips have each bikes_allowed in trips.txt?", limit=30)
    assert any(text.startswith("Rows of trips.txt by bikes_allowed: 2 (no bicycles allowed): 1 row; empty (empty = "
                               "no information (0)): 1 row; in all 2 rows.") for text in got)


def test_a_count_of_a_file_says_that_it_counts_all_rows_not_only_active_ones() -> None:
    got = ask("file_counts", "How many rows has trips.txt and how many trip_id?", limit=30)
    assert "Rows in trips (file trips.txt): 2 (all rows in the file, not only active ones)." in got
    assert "Distinct trip_id in trips (file trips.txt): 2 (all rows in the file, not only active ones)." in got


def test_a_date_gives_both_counts_and_its_services_in_one_sentence() -> None:
    got = ask("date_service", "What runs on 2026-04-04?")
    assert ("On 2026-04-04 (Saturday): after the exceptions 2 trips (services WD); by the weekday flags alone 0 trips "
            "(services none); removed by calendar_dates: none; added: WD; trips.txt has 2 trip_id in all (all rows in the file, "
            "not only active ones).") == got[0]
    got = ask("date_service", "What runs on 2026-04-06?")
    assert ("On 2026-04-06 (Monday): after the exceptions 0 trips (services none); by the weekday flags alone 2 trips "
            "(services WD); removed by calendar_dates: WD; added: none; trips.txt has 2 trip_id in all (all rows in the file, "
            "not only active ones).") == got[0]


def test_a_date_with_a_flag_gives_one_fact_of_the_intersection_and_the_trips_of_the_whole_file() -> None:
    got = ask("date_service", "How many bicycles trips run on 2026-04-04?")
    assert ("Active trips on 2026-04-04 after calendar_dates by bikes_allowed: 2 (no bicycles allowed): 1 trip; empty "
            "(empty = no information (0)): 1 trip; in all 2 active trips; whole trips.txt: 1 trip with bikes_allowed 2, "
            "1 trip with bikes_allowed empty; 2 trips in all (all rows in the file, not only active ones).") == got[0]
    assert not any("wheelchair_accessible" in text for text in got)
    got = ask("date_service", "Which wheelchair trips run on 2026-04-04?")
    assert got[0].startswith("Active trips on 2026-04-04 after calendar_dates by wheelchair_accessible: 1 (can "
                             "accommodate at least one wheelchair): 1 trip; empty")
    assert got[1].startswith("On 2026-04-04 (Saturday): after the exceptions 2 trips")


def test_a_part_about_the_whole_trip_table_takes_the_date_of_the_question() -> None:
    question = "On 4 April 2026, how many active trips ban bikes? And why is the size of the entire trip table not the answer?"
    got = ask("date_service", "Why not take the size of the entire trip table, for bicycles?", question)
    assert got[0].startswith("Active trips on 2026-04-04 after calendar_dates by bikes_allowed")
    assert "whole trips.txt: 1 trip with bikes_allowed 2" in got[0]


def test_a_holiday_with_no_flag_word_gives_the_two_counts_first() -> None:
    got = ask("date_service", "On Christmas, how many trips are active once the exceptions apply, and how many from the "
                              "plain weekday flags?", context="The data is for 2026.")
    assert got[0] == ("On 2026-12-25 (Friday): after the exceptions 2 trips (services WD); by the weekday flags alone 2 "
                      "trips (services WD); removed by calendar_dates: none; added: none; trips.txt has 2 trip_id in all (all rows in "
                      "the file, not only active ones).")


def test_a_date_without_a_word_for_a_flag_gives_no_fact_of_a_flag() -> None:
    got = ask("date_service", "What runs on 2026-04-04?")
    assert not any("bikes_allowed" in text or "wheelchair_accessible" in text for text in got)


def test_a_part_with_a_word_for_the_table_adds_the_counts_of_the_file_after_the_dates() -> None:
    from genai_skopje.gtfs.entities import extract_mentions
    from genai_skopje.gtfs.menu import sure_kinds_of
    from gtfs.test_gtfs_menu import CFG, FEED
    part = "How many trips run on 2026-04-04, and how many are in the whole table?"
    found = extract_mentions(FEED, part, "", CFG)
    kinds = sure_kinds_of(FEED, found, CFG, part)
    assert "date_service" in kinds and kinds[kinds.index("date_service") + 1] == "file_counts"
    plain = "How many trips run on 2026-04-04?"
    assert "file_counts" not in sure_kinds_of(FEED, extract_mentions(FEED, plain, "", CFG), CFG, plain)
