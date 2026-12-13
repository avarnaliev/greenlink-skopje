import json
from pathlib import Path

import pytest

from devfixtures import make_data
from devset import SpecError, run_recipe
from genai_skopje.dataset import DataError, load_manifest

REGISTER = ("reference,made_date,confirmed_date\n"
            "TPO1,2018-04-20,2018-05-25\n"
            "TPO2,2018-04-20,\n"
            "TPO3,20.04.2018,2018-05-25\n"
            "TPO4,2018-05-25,2018-04-20\n"
            "TPO5,2018-04-20,2018-04-20\n")


def feature(reference: str, start: str | None, end: str | None) -> dict:
    return {"type": "Feature", "geometry": None,
            "properties": {"reference": reference, "start_date": start, "entry_date": end}}


ZONES = {"type": "FeatureCollection", "features": [feature("1/A1", "26/11/1971 00:00:00", "01/03/1972 00:00:00"),
                                                   feature("1/A2", None, "01/03/1972 00:00:00")]}


@pytest.fixture
def data(tmp_path: Path) -> Path:
    return make_data(tmp_path, {"SRC_c": ("register.csv", REGISTER.encode()),
                                "SRC_g": ("zones.geojson", json.dumps(ZONES).encode())})


def dates(data: Path, source: str, key: str, start: str = "made_date", end: str = "confirmed_date", **extra: str):
    params = {"source": source, "key": key, "start": start, "end": end} | extra
    return run_recipe("date", params, data, load_manifest(data), ("SRC_c", "SRC_g"), None)


def test_iso_dates_in_a_csv(data: Path) -> None:
    outcome = dates(data, "SRC_c", "TPO1")

    assert outcome.values["days"] == 35
    assert (outcome.values["start_text"], outcome.values["end_text"]) == ("20 April 2018", "25 May 2018")
    assert outcome.kind == "date"
    assert outcome.evidence == ("register.csv, reference=TPO1", "register.csv, made_date column",
                                "register.csv, confirmed_date column")
    assert outcome.raw == ("register.csv, reference=TPO1: made_date '2018-04-20', confirmed_date '2018-05-25'",)


def test_day_month_year_dates_in_geojson(data: Path) -> None:
    outcome = dates(data, "SRC_g", "1/A1", "start_date", "entry_date")

    # 26 Nov 1971 to 1 Mar 1972, over the leap day: 4 + 31 + 31 + 29 + 1 days, the start day not counted.
    assert outcome.values["days"] == 96
    assert outcome.values["start_text"] == "26 November 1971"
    assert outcome.evidence == ("zones.geojson, properties.reference=1/A1",
                                "zones.geojson, properties.start_date column",
                                "zones.geojson, properties.entry_date column")


def test_a_missing_key_is_an_error(data: Path) -> None:
    with pytest.raises(DataError, match="register.csv has no record with reference=TPO9"):
        dates(data, "SRC_c", "TPO9")


@pytest.mark.parametrize("source, key, start, end, missing", [
    ("SRC_c", "TPO2", "made_date", "confirmed_date", "confirmed_date"),
    ("SRC_g", "1/A2", "start_date", "entry_date", "start_date"),
], ids=["empty-csv-cell", "geojson-null"])
def test_an_empty_date_gives_the_not_recorded_answer(data: Path, source: str, key: str, start: str, end: str,
                                                     missing: str) -> None:
    outcome = dates(data, source, key, start, end, not_recorded="{key} has no {missing}.")

    assert outcome.template == "{key} has no {missing}."
    assert outcome.values["missing"] == missing
    assert outcome.values["key"] == key
    assert outcome.kind == "not recorded"


def test_an_empty_date_without_a_not_recorded_answer_is_refused(data: Path) -> None:
    with pytest.raises(SpecError, match="TPO2 has no confirmed_date; give the question a not_recorded answer"):
        dates(data, "SRC_c", "TPO2")


def test_an_unknown_date_format_is_an_error(data: Path) -> None:
    with pytest.raises(DataError, match="register.csv, reference=TPO3: made_date '20.04.2018' is not a date"):
        dates(data, "SRC_c", "TPO3")


def test_an_end_before_the_start_is_an_error(data: Path) -> None:
    # Review, 15.11.2026: never a negative number of days.
    with pytest.raises(DataError, match="register.csv, reference=TPO4: confirmed_date 2018-04-20 is before "
                                        "made_date 2018-05-25"):
        dates(data, "SRC_c", "TPO4")


@pytest.mark.parametrize("source, key, start, end, field", [
    ("SRC_c", "TPO1", "made_date", "end_date", "end_date"),
    ("SRC_g", "1/A1", "felled_date", "entry_date", "properties.felled_date"),
], ids=["csv-header", "geojson-properties"])
def test_a_date_field_missing_from_the_file_is_an_error(data: Path, source: str, key: str, start: str, end: str,
                                                        field: str) -> None:
    # Review, 15.11.2026: a wrong field name is a mistake, not a date that was not recorded.
    with pytest.raises(DataError, match=f"has no field {field}"):
        dates(data, source, key, start, end, not_recorded="{key} has no {missing}.")


def test_the_same_start_and_end_date_is_zero_days(data: Path) -> None:
    # Review, 15.11.2026: the boundary of "end before start".
    assert dates(data, "SRC_c", "TPO5").values["days"] == 0
