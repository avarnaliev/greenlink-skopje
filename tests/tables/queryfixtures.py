"""Invented tables for the question-reading tests of the typed-parts path (neutral names, built by code).

ledger (coarse, one row per date): entry_date, apples, pears, fruit (= apples + pears), rain (0/1), tier (1..5), seq
(running row number). stalls (fine, one row per date and `bin` 0..2): entry_date, bin, apples, pears, tier, seq.
Dates 2025-02-01 .. 2025-02-08. The documents describe the columns in their own words.
"""

from datetime import date, timedelta

from genai_skopje.tables.base import Tables, column_names
from genai_skopje.tables.glossary import build_glossary
from genai_skopje.tables.typedbase import TypedContext

COLUMNS_DOC = """apples: number of apples sold
pears: number of pears sold
fruit: total fruit sold
rain: 1 if it rained that day, otherwise 0
tier: weather category of the day, 1 = dry, 2 = damp
bin: interval of the day, counted from zero
"""


def texts() -> dict[str, str]:
    ledger = ["entry_date,apples,pears,fruit,rain,tier,seq"]
    stalls = ["entry_date,bin,apples,pears,tier,seq"]
    seq = 0
    for n in range(8):
        day = (date(2025, 2, 1) + timedelta(days=n)).isoformat()
        total_a = total_p = 0
        for b in range(3):
            if n == 2 and b == 1:
                continue
            seq += 1
            a, p = n + b + 1, 2 * b + 1
            total_a, total_p = total_a + a, total_p + p
            stalls.append(f"{day},{b},{a},{p},{n % 5 + 1},{seq}")
        ledger.append(f"{day},{total_a},{total_p},{total_a + total_p},{n % 2},{n % 5 + 1},{n + 1}")
    return {"ledger": "\n".join(ledger) + "\n", "stalls": "\n".join(stalls) + "\n"}


def tables() -> Tables:
    return Tables.from_csv_texts(texts())


def context(documents: tuple[tuple[str, str], ...] = (("columns.txt", COLUMNS_DOC),)) -> TypedContext:
    built = tables()
    columns = sorted({c for stem in built.tables for c in column_names(built.rows(stem))})
    return TypedContext(built, documents, glossary=build_glossary(documents, columns))


SHOP_DOC = """walkins: customers who walked in
online: customers who ordered online, reported hourly
total: all customers, walk-in and online, the traffic of both kinds
workflag: 1 when staff worked a shift, otherwise 0
skyclass: sky condition category of the day, 1 = clear, 2 = cloudy
hour: time slot within the day, counted from zero
source: where the customers came from
"""


def shop_texts() -> dict[str, str]:
    """traffic (coarse): visit_date, walkins, online, total (= walkins + online), workflag (0/1), skyclass (1..4),
    windforce (0..5), source (text). grid (fine, `hour` 0..2): visit_date, hour, walkins, online."""
    traffic = ["visit_date,walkins,online,total,workflag,skyclass,windforce,source"]
    grid = ["visit_date,hour,walkins,online"]
    for n in range(6):
        day = (date(2026, 3, 1) + timedelta(days=n)).isoformat()
        w, o = 10 + 3 * n, 4 + n
        traffic.append(f"{day},{w},{o},{w + o},{n % 2},{n % 4 + 1},{n % 6},{'door' if n % 2 else 'web'}")
        grid.extend(f"{day},{h},{w // 3 + h},{o // 3}" for h in range(3))
    return {"traffic": "\n".join(traffic) + "\n", "grid": "\n".join(grid) + "\n"}


def shop_context(documents: tuple[tuple[str, str], ...] = (("shop.txt", SHOP_DOC),)) -> TypedContext:
    built = Tables.from_csv_texts(shop_texts())
    columns = sorted({c for stem in built.tables for c in column_names(built.rows(stem))})
    return TypedContext(built, documents, glossary=build_glossary(documents, columns))


DEPOT_DOC = """windforce: wind strength category of the day, 0 = calm
gustflag: 1 when wind gusts passed the limit, otherwise 0
pallets: pallets counted at the gate
crates: crates counted at the gate
volume: total volume of all goods moved
"""


def depot_context() -> TypedContext:
    """depot (one row per date): log_date, windforce (0..5), gustflag (0/1), pallets, crates, volume (not a sum of the
    others, its description says total)."""
    rows = ["log_date,windforce,gustflag,pallets,crates,volume"]
    for n in range(6):
        day = (date(2026, 5, 1) + timedelta(days=n)).isoformat()
        rows.append(f"{day},{n % 6},{n % 2},{5 + n},{2 * n + 1},{40 + 7 * n}")
    built = Tables.from_csv_texts({"depot": "\n".join(rows) + "\n"})
    columns = sorted({c for stem in built.tables for c in column_names(built.rows(stem))})
    docs = (("depot.txt", DEPOT_DOC),)
    return TypedContext(built, docs, glossary=build_glossary(docs, columns))
