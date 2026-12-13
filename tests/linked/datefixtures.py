"""Synthetic tables with dates for the F03 tests (invented generic names; expected values computed by hand)."""

# Eight events, ISO date-times. Weekdays of March 2031: 3 Mon, 4 Tue, 5 Wed, 6 Thu, 8 Sat, 9 Sun.
EVENT = {
    "ev_key": ["1", "2", "3", "4", "5", "6", "7", "8"],
    "when": ["2031-03-03 09:00", "2031-03-03 17:00:00", "2031-03-04 09:00", "2031-03-05 08:59",
             "2031-03-08 12:00", "2031-03-09 09:00", "2031-03-06 20:30", "2031-03-06 22:00"],
    # coded weekday: row 6 is a Sunday coded "1" (Monday); row 8 has a code that is not in the code map
    "dow": ["1", "1", "2", "3", "6", "1", "4", "9"],
}
WEEKDAY_CODES = {"1": "Monday", "2": "Tue", "3": "wednesday", "4": "Thu", "5": "Fri", "6": "Saturday", "7": "Sun"}

# Day and month both 12 or less in row 1; row 2 can only be day-first; row 3 can only be month-first.
LOG = {
    "log_id": ["1", "2", "3", "4"],
    "when": ["05/06/2024", "13/04/2031", "04/25/2031", "03/03/2031"],
}

# Separate date and time columns.
SPLIT = {
    "date": ["2031-03-03", "2031-03-03", "2031-03-04", ""],
    "clock": ["08:59", "09:00", "17:00", "10:00"],
}

# A long-form table of changes with two keys, several variables and dates (row 5 has an ambiguous date).
CHANGES = {
    "ev_key": ["A", "A", "A", "B", "B"],
    "sub_no": ["1", "1", "2", "1", "1"],
    "variable": ["kind", "age", "kind", "kind", "age"],
    "old_value": ["1", "30", "3", "5", "40"],
    "new_value": ["2", "31", "4", "6", "41"],
    "change_date": ["2031-01-10", "2031-02-10", "2031-02-15", "2031-03-01", "05/06/2024"],
}
