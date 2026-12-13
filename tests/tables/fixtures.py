"""The synthetic data set every step of family F02 tests on (neutral names, built by code, hand-computed facts).

Dates 2025-03-01 .. 2025-03-10, day number n = 1..10.

hourly (stamp_day, slot, alpha, beta, gamma, idx, scaled): one row per (date, slot 0..23), except 2025-03-04 has no
slots 3 and 4 and 2025-03-08 has no slot 23: 240 - 3 = 237 rows. alpha = n + slot; beta = 2 * slot;
gamma = alpha + beta except the row 2025-03-06 slot 12 (gamma = alpha + beta + 1); idx = running row number 1..237;
scaled = alpha / 4 with two decimals.

daily (stamp_day, alpha, beta, gamma, idx): one row per date. alpha = hourly sum of the date, except 2025-03-07 where
it is that sum + 10; beta = hourly sum; gamma = alpha + beta; idx = n.

Hand-computed numbers
- A full day: alpha = 24n + 276 (sum of slots 0..23 is 276), beta = 552.
- 2025-03-04 (n=4, slots 3 and 4 missing): alpha = 372 - (4+3) - (4+4) = 357; beta = 552 - 6 - 8 = 538.
- 2025-03-08 (n=8, slot 23 missing): alpha = 468 - (8+23) = 437; beta = 552 - 46 = 506.
- Hourly per-date alpha: 300, 324, 348, 357, 396, 420, 444, 437, 492, 516.
- Daily alpha: 300, 324, 348, 357, 396, 420, 454, 437, 492, 516 (03-07 is +10).
- Daily beta: 552 on every date except 538 on 03-04 and 506 on 03-08.
- Daily gamma: 852, 876, 900, 895, 948, 972, 1006, 943, 1044, 1068.
- Totals hourly: alpha 4034 (24*55 + 2760 - 46), beta 5460 (5520 - 14 - 46), gamma 9495 (4034 + 5460 + 1).
- Totals daily: alpha 4044, beta 5460, gamma 9504, idx 55.
- Identity gamma = alpha + beta: violated in 1 hourly row (2025-03-06 slot 12), in 0 daily rows.
- Agreement daily vs hourly: alpha differs on 1 date (03-07, by 10); gamma on 2 dates (03-06 by 1, 03-07 by 10);
  beta on none.
- idx 5: daily -> 2025-03-05; hourly -> 2025-03-01 slot 4 (day 1 holds idx 1..24).
- Extremes of daily: alpha min 300 (03-01), max 516 (03-10); beta min 506 (03-08), max 552 tied on 8 dates (03-01,
  02, 03, 05, 06, 07, 09, 10); gamma min 852 (03-01), max 1068 (03-10); idx min 1, max 10.
- Grain: hourly most common 24 rows per date (8 dates), daily 1.
"""

from datetime import date, timedelta

from genai_skopje.tables.base import Tables

MISSING_SLOTS = {date(2025, 3, 4): {3, 4}, date(2025, 3, 8): {23}}

README_TEXT = """Notes on the two files
The column scaled is alpha divided by the constant 4.
The column idx is a running record number in each file.
The daily and hourly files should agree on their shared measures.
"""

METADATA_JSON = """{
  "title": "Sample measurements",
  "fields": [
    {"name": "alpha", "type": "integer", "unit": "units"},
    {"name": "beta", "type": "integer", "unit": "units"},
    {"name": "scaled", "type": "number", "unit": "units"}
  ],
  "scaling": {"divisor": 4, "applies_to": "scaled"},
  "record_count": 240
}
"""


def fixture_texts() -> dict[str, str]:
    """The CSV text of each table by stem."""
    hourly = ["stamp_day,slot,alpha,beta,gamma,idx,scaled"]
    daily = ["stamp_day,alpha,beta,gamma,idx"]
    idx = 0
    for n in range(1, 11):
        day = date(2025, 3, 1) + timedelta(days=n - 1)
        sum_alpha = sum_beta = 0
        for slot in range(24):
            if slot in MISSING_SLOTS.get(day, ()):
                continue
            idx += 1
            alpha, beta = n + slot, 2 * slot
            gamma = alpha + beta + (1 if (day, slot) == (date(2025, 3, 6), 12) else 0)
            sum_alpha += alpha
            sum_beta += beta
            hourly.append(f"{day.isoformat()},{slot},{alpha},{beta},{gamma},{idx},{alpha / 4:.2f}")
        if day == date(2025, 3, 7):
            sum_alpha += 10
        daily.append(f"{day.isoformat()},{sum_alpha},{sum_beta},{sum_alpha + sum_beta},{n}")
    return {"hourly": "\n".join(hourly) + "\n", "daily": "\n".join(daily) + "\n"}


def build_fixture() -> Tables:
    return Tables.from_csv_texts(fixture_texts())
