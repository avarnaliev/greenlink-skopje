"""Synthetic linked tables for the F03 tests: invented generic names, built in code (no real data).

The three tables event (10 rows), unit (15 rows) and member (25 rows) are written below as CSV text, so the expected
values in the tests can be checked by reading them:

- event: ev_key 1..10; kind is a coded column (1, 2, 3 and 9 = "no data"; event 8 writes the code 2 as "02"); flag_a is a
  0/1 flag (events 2, 3, 5, 8; event 5 writes "01"); prob is a probability-like number (event 4 "n/a" and event 6 empty
  are not numbers).
- unit: units of an event (ev_key + sub_no). Event 1 has two units, 3 has three, 6 and 8 have two, the others one.
  flag_a is a 0/1 flag too (rows 3, 5, 9, 12, 13). Members of event 1 all sit in unit 1: unit (1, 2) has no member.
- member: ev_key + sub_no, age (0 is valid; 999 is the "no data" code; row 17 is empty) and grp (coded; 9 = "no data").
"""

import random

from genai_skopje.linked.table import Table, TableSet

EVENT_CSV = """ev_key,kind,flag_a,prob
1,1,0,0.5
2,2,1,0.25
3,2,1,0.125
4,3,0,n/a
5,9,01,0.0625
6,1,0,
7,2,0,1.0
8,02,1,0.5
9,9,0,0.25
10,3,0,0.0
"""

UNIT_CSV = """ev_key,sub_no,flag_a
1,1,0
1,2,0
2,1,1
3,1,0
3,2,1
3,3,0
4,1,0
5,1,0
6,1,1
6,2,0
7,1,0
8,1,1
8,2,1
9,1,0
10,1,0
"""

MEMBER_CSV = """ev_key,sub_no,age,grp
1,1,30,1
1,1,0,2
2,1,45,1
3,1,7,2
3,2,12,1
3,3,999,9
3,3,4,2
4,1,60,1
5,1,3,2
5,1,25,1
6,1,18,1
6,2,4,2
7,1,33,9
7,1,5,1
8,1,2,2
8,2,70,1
9,1,,1
10,1,5,2
10,1,41,1
1,1,9,2
2,1,1,2
4,1,29,1
6,1,0,2
9,1,11,1
7,1,999,9
"""

KIND_CODES = {"1": "Alpha", "2": "Beta", "3": "Gamma", "5": "Beta", "9": "Unknown"}
GRP_CODES = {"1": "Left", "2": "Right", "9": "Unknown"}
AGE_CODES = {"999": "Not known"}


def small_set() -> TableSet:
    """The three small tables with the codebook of kind (event), grp and age (member)."""
    tables = {t.name: t for t in (Table.from_csv_text("event", EVENT_CSV), Table.from_csv_text("unit", UNIT_CSV),
                                  Table.from_csv_text("member", MEMBER_CSV))}
    return TableSet(
        tables,
        codes={("event", "kind"): KIND_CODES, ("member", "grp"): GRP_CODES, ("member", "age"): AGE_CODES},
        missing={("event", "kind"): frozenset({"9"}), ("member", "grp"): frozenset({"9"}),
                 ("member", "age"): frozenset({"999"})},
    )


def big_set(members: int = 180_000, seed: int = 7) -> TableSet:
    """event (members/6 rows), unit (members/2 rows, three per event) and member (`members` rows, two per unit),
    built as columns directly. kind = ev_key % 4 + 1, member age = row % 90, grp = row % 2 + 1,
    prob = (ev_key % 100) / 100; the flags are random."""
    rng = random.Random(seed)
    events = members // 6
    ev_keys = [str(i) for i in range(1, events + 1)]
    event = Table("event", {"ev_key": ev_keys, "kind": [str(i % 4 + 1) for i in range(1, events + 1)],
                            "flag_a": [str(rng.randint(0, 1)) for _ in ev_keys],
                            "prob": [str((i % 100) / 100) for i in range(1, events + 1)]})
    unit_ev = [e for e in ev_keys for _ in range(3)]
    sub_no = [str(n) for _ in ev_keys for n in (1, 2, 3)]
    unit = Table("unit", {"ev_key": unit_ev, "sub_no": sub_no, "flag_a": [str(rng.randint(0, 1)) for _ in unit_ev]})
    member_ev = [e for e in unit_ev for _ in range(2)]
    member_no = [n for n in sub_no for _ in range(2)]
    member = Table("member", {"ev_key": member_ev, "sub_no": member_no,
                              "age": [str(i % 90) for i in range(len(member_ev))],
                              "grp": [str(i % 2 + 1) for i in range(len(member_ev))]})
    return TableSet({"event": event, "unit": unit, "member": member},
                    codes={("member", "grp"): GRP_CODES}, missing={("member", "grp"): frozenset({"9"})})
