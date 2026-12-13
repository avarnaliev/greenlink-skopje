"""Tests of gtfs/pathways.py on an invented mini feed (invented ids, times and coordinates).

Station S1 with entrances E1, E2, generic node N1, platform PL1 (level 0) with boarding area BA1, platform PL2
(level 1). Pathways (id: from -> to, mode, bidirectional, seconds):
  PW1: E1 -> N1, walkway(1), one way, 30        PW2: N1 -> PL1, stairs(2), both ways, 20
  PW3: N1 -> PL2, elevator(5), one way, 50      PW4: E2 -> N1, walkway(1), both ways, 0
  PW5: PL1 -> PL2, escalator(4), one way, time empty (not a connection)
  PW6: PL1 -> BA1, walkway(1), both ways, 10    PW7: PL2 -> N1, stairs(2), one way, time "x" (damaged)
"""

import pytest

from genai_skopje.gtfs.facts import Fact, Feed, ModeSet
from genai_skopje.gtfs.pathways import (build_graph, departure_facts, format_time, parse_time, route_facts,
                                        shortest)

STOPS = """stop_id,stop_lat,stop_lon,location_type,parent_station,level_id
S1,41.0000,21.0000,1,,
E1,41.0003,21.0000,2,S1,L0
E2,41.0000,21.0004,2,S1,L0
N1,41.0001,21.0000,3,S1,L0
PL1,41.0001,21.0001,0,S1,L0
BA1,41.0001,21.0002,4,PL1,L0
PL2,41.0002,21.0002,,S1,L1
S2,41.0100,21.0100,1,,
P3,41.0101,21.0100,0,S2,
"""
PATHWAYS = """pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time
PW1,E1,N1,1,0,30
PW2,N1,PL1,2,1,20
PW3,N1,PL2,5,0,50
PW4,E2,N1,1,1,0
PW5,PL1,PL2,4,0,
PW6,PL1,BA1,1,1,10
PW7,PL2,N1,2,0,x
"""
LEVELS = "level_id,level_index\nL0,0\nL1,-1\n"


def feed(pathways: str = PATHWAYS) -> Feed:
    return Feed.from_csv_texts({"stops": STOPS, "pathways": pathways, "levels": LEVELS})


NO_ELEVATOR = ModeSet("no elevator", frozenset({1, 2, 4}))


def by_name(facts: list[Fact], text: str) -> Fact:
    matches = [f for f in facts if f.name == text]
    assert matches, f"no fact named {text!r} in {[f.name for f in facts]}"
    return matches[0]


def test_graph_counts_unusable_and_keeps_zero():
    graph = build_graph(feed())
    assert graph.unusable == 2                      # PW5 empty time, PW7 damaged time
    assert shortest(graph, "E2", "N1", None).seconds == 0   # zero seconds is a connection


def test_directed_shortest_and_legs():
    graph = build_graph(feed())
    path = shortest(graph, "E1", "PL2", None)
    assert path.seconds == 80 and [leg.pathway_id for leg in path.legs] == ["PW1", "PW3"]
    assert [leg.row for leg in path.legs] == [1, 3]
    assert shortest(graph, "E1", "BA1", None).seconds == 60      # 30 + 20 + 10


def test_one_way_has_no_reverse_but_bidirectional_has():
    graph = build_graph(feed())
    assert shortest(graph, "N1", "E1", None) is None                 # PW1 is one way
    assert shortest(graph, "PL1", "N1", None).seconds == 20          # PW2 is both ways
    assert shortest(graph, "PL2", "N1", None) is None                # PW7 is damaged, PW3 one way


def test_undirected_finds_what_directed_cannot():
    graph = build_graph(feed())
    path = shortest(graph, "N1", "E1", None, directed=False)
    assert path.seconds == 30 and path.legs[0].reverse
    assert shortest(graph, "PL2", "PL1", None, directed=False).seconds == 70   # 50 + 20


def test_mode_filter():
    graph = build_graph(feed())
    assert shortest(graph, "E2", "PL2", NO_ELEVATOR.modes) is None     # PW3 is an elevator
    assert shortest(graph, "E2", "PL1", frozenset({1})) is None        # stairs not allowed
    assert shortest(graph, "E2", "PL1", frozenset({1, 2})).seconds == 20


def test_same_place_and_unknown_place():
    graph = build_graph(feed())
    assert shortest(graph, "E1", "E1", None).seconds == 0
    assert shortest(graph, "E1", "NOPE", None) is None
    assert shortest(graph, "NOPE", "E1", None) is None


def test_route_facts_pair_directions_and_no_path():
    facts = route_facts(feed(), ["E1", "PL2"], [NO_ELEVATOR], 500)
    assert by_name(facts, "shortest time from E1 to PL2 with modes all modes").value == 80
    assert by_name(facts, "no path from PL2 to E1 with modes all modes").value is None
    label = "no elevator [1 walkway, 2 stairs, 4 escalator]"
    assert by_name(facts, f"no path from E1 to PL2 with modes {label}").value is None
    undirected = " (undirected graph: every pathway usable both ways)"
    assert by_name(facts, f"shortest time from PL2 to E1 with modes all modes{undirected}").value == 80
    # PL2 -> N1 by PW3 backwards (50), N1 -> E1 by PW1 backwards (30) = 80


def test_route_facts_legs_with_mode_meaning_and_refs():
    facts = route_facts(feed(), ["E1", "PL2"], [], 500)
    leg1 = by_name(facts, "leg 1 of the shortest path from E1 to PL2 with modes all modes: pathway PW1 from E1 "
                          "to N1, mode 1 (walkway)")
    leg2 = by_name(facts, "leg 2 of the shortest path from E1 to PL2 with modes all modes: pathway PW3 from N1 "
                          "to PL2, mode 5 (elevator)")
    assert (leg1.value, leg2.value) == (30, 50)
    assert leg1.refs[0].file == "pathways" and leg1.refs[0].row == 1 and leg1.refs[0].field == "traversal_time"
    assert leg2.refs[0].row == 3
    total = by_name(facts, "shortest time from E1 to PL2 with modes all modes")
    assert [r.row for r in total.refs] == [1, 3]


def test_route_facts_best_entrance_and_times():
    facts = route_facts(feed(), ["PL1"], [], 500)
    assert by_name(facts, "shortest time from E1 to PL1 with modes all modes").value == 50
    assert by_name(facts, "shortest time from E2 to PL1 with modes all modes").value == 20
    best = by_name(facts, "best entrance to PL1 with modes all modes")
    assert best.value == "E2" and best.note == "20 s"
    # The boarding area (child of the platform) finds the entrances of the same station: 20 + 10 and 50 + 10.
    facts = route_facts(feed(), ["BA1"], [], 500)
    assert by_name(facts, "best entrance to BA1 with modes all modes").note == "30 s"


def test_route_facts_entrance_without_path_for_a_mode_set():
    facts = route_facts(feed(), ["PL2"], [NO_ELEVATOR], 500)
    assert by_name(facts, "best entrance to PL2 with modes all modes").value == "E2"
    label = "no elevator [1 walkway, 2 stairs, 4 escalator]"
    assert by_name(facts, f"no path from any entrance of the station to PL2 with modes {label}").value is None


def test_route_facts_no_entrance_facts_for_an_entrance_or_a_station_without_entrances():
    facts = route_facts(feed(), ["E1", "S1", "P3"], [], 500)
    assert not [f for f in facts if f.name.startswith("best entrance")]   # E1, S1: not platforms; S2: no entrance


def test_route_facts_reports_unusable_pathways_first():
    facts = route_facts(feed(), ["E1", "PL2"], [], 500)
    assert facts[0].value == 2 and facts[0].unit == "count"
    assert facts[0].refs[0].file == "pathways" and facts[0].refs[0].row is None


def test_route_facts_limit_and_directed_before_undirected():
    facts = route_facts(feed(), ["E1", "PL2"], [NO_ELEVATOR], 3)
    assert len(facts) == 3 and all("undirected" not in f.name for f in facts)
    assert route_facts(feed(), ["E1", "PL2"], [], 0) == []


def test_route_facts_damaged_and_missing_inputs():
    assert route_facts(Feed({}), ["E1", "PL2"], [], 50)[0].value is None        # no pathways: no path
    assert [f.name for f in route_facts(feed(), [], [], 50)] == [route_facts(feed(), [], [], 50)[0].name]
    only_stop = route_facts(Feed.from_csv_texts({"stops": STOPS}), ["E1"], [], 50)
    assert all(f.value is None or f.unit for f in only_stop)
    broken = feed("pathway_id,from_stop_id\nPW1,E1\n,,\n")
    assert route_facts(broken, ["E1", "PL1"], [], 50)[0].value == 2             # both rows unusable


def test_parent_cycle_does_not_hang():
    text = "stop_id,location_type,parent_station\nA,0,B\nB,0,A\nE,2,A\n"
    facts = route_facts(Feed.from_csv_texts({"stops": text}), ["A"], [], 50)
    assert isinstance(facts, list)


def test_departure_between_two_locations():
    # E2 -> PL2: 0 + 50 = 50 s; with a buffer of 120 s: 170 s; 09:00:00 - 170 s = 08:57:10.
    facts = departure_facts(feed(), "E2", "PL2", None, "09:00:00", 120)
    by = {f.name: f for f in facts}
    assert by["walking time from E2 to PL2 with modes all modes"].value == 50
    assert by["time needed from E2 to PL2 with a buffer of 120 s"].value == 170
    latest = by["latest start from E2 to be at PL2 by 09:00:00"]
    assert latest.value == "08:57:10" and latest.unit == "time"
    assert any(f.name.startswith("leg 2 ") and f.topic == "departure" for f in facts)


def test_departure_past_midnight_input_and_before_midnight_result():
    facts = departure_facts(feed(), "E2", "PL2", None, "24:30:00", 120)
    assert [f for f in facts if f.name.startswith("latest start")][0].value == "24:27:10"
    # 00:01:00 = 60 s; needed 170 s; 60 - 170 = -110 s: before 00:00:00.
    early = [f for f in departure_facts(feed(), "E2", "PL2", None, "00:01:00", 120)
             if f.name.startswith("latest start")][0]
    assert early.value == "-00:01:50" and "before 00:00:00" in early.note


def test_departure_without_origin_uses_best_entrance():
    # Best entrance to PL1 is E2 (20 s); with a buffer of 60 s: 80 s; 08:00:00 - 80 s = 07:58:40.
    facts = departure_facts(feed(), None, "PL1", None, "08:00:00", 60)
    latest = [f for f in facts if f.name.startswith("latest start")][0]
    assert "from E2 " in latest.name and latest.value == "07:58:40"


def test_departure_mode_set_and_failures():
    no_path = departure_facts(feed(), "E2", "PL2", NO_ELEVATOR, "09:00:00", 0)
    assert len(no_path) == 1 and no_path[0].value is None
    assert departure_facts(feed(), None, "PL2", NO_ELEVATOR, "09:00:00", 0)[0].value is None
    assert departure_facts(feed(), None, "E1", None, "09:00:00", 0)[0].value is None   # an entrance has none
    assert departure_facts(feed(), "E2", "PL2", None, "9am", 0) == []
    assert departure_facts(feed(), "E2", "PL2", None, "09:00:00", -1) == []
    assert departure_facts(Feed({}), "E2", "PL2", None, "09:00:00", 0)[0].value is None


def test_time_helpers():
    assert parse_time("9:05:07") == 32707 and parse_time("26:00:00") == 93600
    assert parse_time("09:60:00") is None and parse_time("") is None and parse_time("1:2:3") is None
    assert format_time(32707) == "09:05:07" and format_time(0) == "00:00:00" and format_time(-59) == "-00:00:59"
