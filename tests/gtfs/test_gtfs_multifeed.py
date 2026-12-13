"""Synthetic and robustness tests for the multi-feed GTFS extension (G3 Part B).

Uses two completely invented small GTFS ZIP archives with different operators,
different stops/routes, >24:00 after-midnight departures, boarding/alighting
restrictions (pickup_type=1 / drop_off_type=1), and calendar_dates exceptions.
"""

import hashlib
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.dataset import Question, Source
from genai_skopje.families.by_part import part_facts
from genai_skopje.families.provider import NotRecognized
from genai_skopje.gtfs.provider import GtfsProvider


def _make_zip(tmp_path: Path, sid: str, filename: str, tables: dict[str, str]) -> Source:
    rel = f"sources/{sid}__{filename}"
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in tables.items():
            zf.writestr(name, content.encode("utf-8"))
    data = path.read_bytes()
    return Source(sid, rel, "test", filename, "Synth Transit", "CC-BY-4.0", len(data),
                  hashlib.sha256(data).hexdigest())


def _two_synth_feeds(tmp_path: Path, *, with_fares: bool = False, with_wheelchair: bool = False,
                     end_date: str = "20270510") -> tuple[dict[str, Source], tuple[str, ...]]:
    extra_trip_h = ",wheelchair_accessible" if with_wheelchair else ""
    extra_trip_v = ",1" if with_wheelchair else ""
    extra_stop_h = ",wheelchair_boarding" if with_wheelchair else ""
    extra_stop_v = ",1" if with_wheelchair else ""

    feed_alpha = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nOP_A,Northline Coach,https://example.invalid,UTC\n",
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            f"SVC_A,1,1,1,1,1,1,1,20270510,{end_date}\n"
        ),
        "routes.txt": (
            "route_id,agency_id,route_short_name,route_long_name,route_type\n"
            "L10,OP_A,L10,HARBOR TO HUB,3\n"
            "L12,OP_A,L12,HARBOR EXPRESS,3\n"
        ),
        "stops.txt": (
            f"stop_id,stop_name,stop_lat,stop_lon,parent_station{extra_stop_h}\n"
            f"S_HARB,HARBOR PIER,42.100,21.100,{extra_stop_v}\n"
            f"S_HUB1,CENTRAL HUB,42.200,21.200,{extra_stop_v}\n"
            f"S_HUB2,CENTRAL HUB,42.200,21.200,{extra_stop_v}\n"
            f"S_AIR,EAST AIRFIELD,42.300,21.300,{extra_stop_v}\n"
        ),
        "trips.txt": (
            f"route_id,service_id,trip_id,direction_id{extra_trip_h}\n"
            f"L10,SVC_A,TA_1,0{extra_trip_v}\n"
            f"L12,SVC_A,TA_2,0{extra_trip_v}\n"
            f"L10,SVC_A,TA_LATE,0{extra_trip_v}\n"
        ),
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type\n"
            # TA_1: 08:00 -> 08:40 (restricted drop_off=1 on TA_2 at hub to test drop_off_type filtering!)
            "TA_1,08:00:00,08:00:00,S_HARB,1,0,0\n"
            "TA_1,08:40:00,08:40:00,S_HUB1,2,0,0\n"
            # TA_2 arrives earlier (08:30) BUT drop_off_type=1 at hub so passengers cannot alight there!
            "TA_2,08:05:00,08:05:00,S_HARB,1,0,0\n"
            "TA_2,08:30:00,08:30:00,S_HUB1,2,0,1\n"
            # After-midnight >24:00 trip
            "TA_LATE,24:15:00,24:15:00,S_HARB,1,0,0\n"
            "TA_LATE,24:50:00,24:50:00,S_HUB1,2,0,0\n"
        ),
    }

    feed_beta = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nOP_B,Southline Bus,https://example.invalid,UTC\n",
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            f"SVC_B,1,1,1,1,1,1,1,20270510,{end_date}\n"
        ),
        "routes.txt": (
            "route_id,agency_id,route_short_name,route_long_name,route_type\n"
            "L12,OP_B,L12,SHARED LINE,3\n"
            "L20,OP_B,L20,HUB TO AIRFIELD,3\n"
            "L25,OP_B,L25,HUB TO CAMPUS,3\n"
        ),
        "stops.txt": (
            f"stop_id,stop_name,stop_lat,stop_lon,parent_station{extra_stop_h}\n"
            f"S_HARB,HARBOR PIER,42.100,21.100,{extra_stop_v}\n"
            f"S_HUB1,CENTRAL HUB,42.200,21.200,{extra_stop_v}\n"
            f"S_HUB2,CENTRAL HUB,42.200,21.200,{extra_stop_v}\n"
            f"S_AIR,EAST AIRFIELD,42.300,21.300,{extra_stop_v}\n"
            f"S_CAMP,HILL CAMPUS,42.350,21.350,{extra_stop_v}\n"
        ),
        "trips.txt": (
            f"route_id,service_id,trip_id,direction_id{extra_trip_h}\n"
            f"L20,SVC_B,TB_1,0{extra_trip_v}\n"
            f"L20,SVC_B,TB_2,0{extra_trip_v}\n"
            f"L20,SVC_B,TB_REV,1{extra_trip_v}\n"
            f"L20,SVC_B,TB_LATE,0{extra_trip_v}\n"
        ),
        "stop_times.txt": (
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence,pickup_type,drop_off_type\n"
            # TB_1 leaves at 08:45 (5 min after TA_1 08:40 -> fails 10-min transfer rule!)
            "TB_1,08:45:00,08:45:00,S_HUB1,1,0,0\n"
            "TB_1,09:15:00,09:15:00,S_AIR,2,0,0\n"
            # TB_2 leaves at 08:55 (15 min after TA_1 08:40 -> succeeds!)
            "TB_2,08:55:00,08:55:00,S_HUB1,1,0,0\n"
            "TB_2,09:25:00,09:25:00,S_AIR,2,0,0\n"
            # Reverse trip EAST AIRFIELD -> CENTRAL HUB (must be excluded for HUB -> AIRFIELD)
            "TB_REV,05:00:00,05:00:00,S_AIR,1,0,0\n"
            "TB_REV,05:30:00,05:30:00,S_HUB1,2,0,0\n"
            # After-midnight departure 25:05:00 -> 25:35:00 (15 min after TA_LATE 24:50)
            "TB_LATE,25:05:00,25:05:00,S_HUB1,1,0,0\n"
            "TB_LATE,25:35:00,25:35:00,S_AIR,2,0,0\n"
        ),
    }

    if with_fares:
        feed_alpha["fare_attributes.txt"] = "fare_id,price,currency_type,payment_method,transfers\nF1,2.50,EUR,0,0\n"

    s_a = _make_zip(tmp_path, "SRC_a", "op_alpha.zip", feed_alpha)
    s_b = _make_zip(tmp_path, "SRC_b", "op_beta.zip", feed_beta)
    return {"SRC_a": s_a, "SRC_b": s_b}, ("SRC_a", "SRC_b")


def _settings(gtfs_on: bool = True, multifeed_on: bool = True):
    base = load_run_settings()
    return replace(base, answering=replace(base.answering, family_gtfs=gtfs_on, family_gtfs_multifeed=multifeed_on))


def test_multi_catalog_stops_and_routes(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path)
    st = _settings(True)
    ctx = "Two operator GTFS packages for 10 May 2027."

    # Stops: A has 3 rows, B has 3 rows = 6 concatenated, S_HUB1 shared (overlap=1) -> 5 distinct stop_ids,
    # only 4 distinct (lat, lon) pairs (S_HUB1 and S_HUB2 share 42.200, 21.200)
    q1 = Question("q-stops", "c1", "transport", "Combining both stop tables yields 6 rows. How many distinct stop IDs are present, and is that the physical stop count?", ctx, sids)
    rec1 = GtfsProvider().recognize(q1, sources, tmp_path, (), st)
    assert rec1 is not None
    f1 = part_facts(rec1, rec1.parts[0], rec1.sure_kinds(rec1.parts[0]), None, st.answering)
    assert f1 and "5 distinct stop_ids" in f1[0].sentence and "cannot" in f1[0].sentence
    assert "5" in f1[0].keys and "4" in f1[0].keys
    assert all(rec1.locate(ref) is not None for ref in f1[0].refs)

    # Routes: A has {L10, L12} (2), B has {L12, L20, L25} (3), overlap=1 (L12), B adds 2, union=4
    q2 = Question("q-routes", "c1", "transport", "Does operator alpha alone hold all routes? How many extra route identifiers come from beta?", ctx, sids)
    rec2 = GtfsProvider().recognize(q2, sources, tmp_path, (), st)
    assert rec2 is not None and len(rec2.parts) == 2
    f2 = part_facts(rec2, rec2.parts[1], rec2.sure_kinds(rec2.parts[1]), None, st.answering)
    assert f2 and "2 additional route_ids" in f2[0].sentence and "4 distinct route_ids" in f2[0].sentence


def test_multi_audit_accessibility_fares_and_calendar(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path, with_fares=False, with_wheelchair=False, end_date="20270510")
    st = _settings(True)
    ctx = "Timetable snapshot for 10 May 2027."

    # Wheelchair columns absent
    q_wc = Question("q-wc", "c1", "transport", "Can these feeds confirm wheelchair-accessible buses on this route?", ctx, sids)
    rec_wc = GtfsProvider().recognize(q_wc, sources, tmp_path, (), st)
    assert rec_wc is not None
    fw = part_facts(rec_wc, rec_wc.parts[0], rec_wc.sure_kinds(rec_wc.parts[0]), None, st.answering)
    assert fw and "cannot" in fw[0].sentence.lower()

    # Fare files absent
    q_f = Question("q-fare", "c1", "transport", "What is the ticket fare? Does a missing fare table mean it is free?", ctx, sids)
    rec_f = GtfsProvider().recognize(q_f, sources, tmp_path, (), st)
    assert rec_f is not None
    ff = part_facts(rec_f, rec_f.parts[0], rec_f.sure_kinds(rec_f.parts[0]), None, st.answering)
    assert ff and "not given" in ff[0].sentence and "not mean" in ff[0].sentence

    # Calendar single-day end_date vs tomorrow (2027-05-11)
    q_c = Question("q-cal", "c1", "transport", "Every weekday flag is set; can I rely on these timetables for tomorrow too?", ctx, sids)
    rec_c = GtfsProvider().recognize(q_c, sources, tmp_path, (), st)
    assert rec_c is not None
    fc = part_facts(rec_c, rec_c.parts[0], rec_c.sure_kinds(rec_c.parts[0]), None, st.answering)
    assert fc and "2027-05-11" in fc[0].sentence and "0 active services" in fc[0].sentence

    # Positive check: when fares and wheelchair columns ARE present, reports positive counts
    pos_dir = tmp_path / "pos"
    pos_dir.mkdir(exist_ok=True)
    sources2, sids2 = _two_synth_feeds(pos_dir, with_fares=True, with_wheelchair=True, end_date="20270520")
    rec_wc2 = GtfsProvider().recognize(q_wc, sources2, pos_dir, (), st)
    fw2 = part_facts(rec_wc2, rec_wc2.parts[0], rec_wc2.sure_kinds(rec_wc2.parts[0]), None, st.answering)
    assert fw2 and "Accessibility columns found" in fw2[0].sentence
    rec_f2 = GtfsProvider().recognize(q_f, sources2, pos_dir, (), st)
    ff2 = part_facts(rec_f2, rec_f2.parts[0], rec_f2.sure_kinds(rec_f2.parts[0]), None, st.answering)
    assert ff2 and "Fare tables present" in ff2[0].sentence


def test_multi_itinerary_cross_feed_restrictions_and_after_midnight(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path)
    st = _settings(True)
    ctx_2leg = (
        "Transfer rule: changing vehicles at CENTRAL HUB requires a minimum of 10 minutes. "
        "Operating date is 2027-05-10. "
        "Corridor: HARBOR PIER -> CENTRAL HUB -> EAST AIRFIELD."
    )

    # Named invalid connection: L10 arriving 08:40 -> L20 leaving 08:45 (5 min < 10 min)
    q_conn = Question("q-conn", "c1", "transport", "Line L10 arrives at Central Hub at 08:40 and L20 leaves at 08:45. Does that connection work?", ctx_2leg, sids)
    rec_conn = GtfsProvider().recognize(q_conn, sources, tmp_path, (), st)
    assert rec_conn is not None
    f_conn = part_facts(rec_conn, rec_conn.parts[0], rec_conn.sure_kinds(rec_conn.parts[0]), None, st.answering)
    assert f_conn and "cannot" in f_conn[0].sentence and "5 minutes" in f_conn[0].sentence and "10 minutes" in f_conn[0].sentence
    assert "08:55:00" in f_conn[0].sentence  # next valid onward bus

    # Earliest cross-feed itinerary from 07:50: TA_2 has drop_off_type=1 so MUST use TA_1 (08:00->08:40) + TB_2 (08:55->09:25)
    q_earl = Question("q-earl", "c1", "transport", "Leaving Harbor Pier at 07:50, what is the earliest arrival at East Airfield and which buses work?", ctx_2leg, sids)
    rec_earl = GtfsProvider().recognize(q_earl, sources, tmp_path, (), st)
    assert rec_earl is not None
    f_earl = part_facts(rec_earl, rec_earl.parts[0], rec_earl.sure_kinds(rec_earl.parts[0]), None, st.answering)
    assert f_earl and "09:25:00" in f_earl[0].sentence and "L10" in f_earl[0].sentence and "L20" in f_earl[0].sentence
    assert "L12" not in f_earl[0].sentence  # TA_2 had drop_off_type=1!

    # After-midnight >24:00 cross-feed itinerary: leaving at 24:00 -> TA_LATE (24:15->24:50) + TB_LATE (25:05->25:35)
    q_late = Question("q-late", "c1", "transport", "Leaving Harbor Pier at 24:00, what is the earliest arrival at East Airfield?", ctx_2leg, sids)
    rec_late = GtfsProvider().recognize(q_late, sources, tmp_path, (), st)
    assert rec_late is not None
    f_late = part_facts(rec_late, rec_late.parts[0], rec_late.sure_kinds(rec_late.parts[0]), None, st.answering)
    assert f_late and "25:35:00" in f_late[0].sentence

    # Directional earliest and latest departures (excluding reverse trip TB_REV at 05:00)
    q_fl = Question("q-fl", "c1", "transport", "List the earliest and latest departures from Central Hub to East Airfield.", "10 May 2027.", sids)
    rec_fl = GtfsProvider().recognize(q_fl, sources, tmp_path, (), st)
    assert rec_fl is not None
    f_fl = part_facts(rec_fl, rec_fl.parts[0], rec_fl.sure_kinds(rec_fl.parts[0]), None, st.answering)
    assert f_fl and "08:45:00" in f_fl[0].sentence and "25:05:00" in f_fl[0].sentence and "05:00:00" not in f_fl[0].sentence


def test_multi_feed_refuses_non_transit_and_redos_safe(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path)
    st = _settings(True)
    # Non-transit building question over mixed sources must be refused
    q_bld = Question("q-bld", "c1", "buildings", "What is the enclosed LoD 2.2 roof volume of building 999?", "", sids)
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q_bld, sources, tmp_path, (), st)

    # 200 KB input finishes fast in recognize_multi_feed with no ReDoS
    from genai_skopje.gtfs.multifeed import recognize_multi_feed
    huge = "x" * 200_000 + " how many distinct routes across operators " + "9" * 5000
    q_huge = Question("q-huge", "c1", "transport", huge, "10 May 2027.", sids)
    t0 = time.perf_counter()
    rec = recognize_multi_feed(q_huge, sources, tmp_path, (), st)
    elapsed = time.perf_counter() - t0
    assert rec is not None
    assert elapsed < 0.1


def test_gtfs_off_hash_invariant(tmp_path: Path) -> None:
    base = load_run_settings()
    prompts = load_prompts()
    assert base.answering.family_gtfs is False
    assert base.answering.family_gtfs_multifeed is False
    assert set(base.answering.gtfs_multi_itinerary_words).isdisjoint(base.answering.gtfs_multi_first_last_words)

    # With both flags off, tweaking gtfs_multi_* leaves run_hash unchanged.
    tweaked = replace(base, answering=replace(base.answering, gtfs_multi_fare_words=("ticket",)))
    assert base.run_hash(prompts.hashes) == tweaked.run_hash(prompts.hashes)

    # With family_gtfs=True and family_gtfs_multifeed=False, gtfs_multi_* are still excluded from run_hash
    # and multi-feed recognition is never invoked.
    gtfs_only = replace(base, answering=replace(base.answering, family_gtfs=True, family_gtfs_multifeed=False))
    gtfs_only_tweak = replace(gtfs_only, answering=replace(gtfs_only.answering, gtfs_multi_fare_words=("ticket",)))
    assert gtfs_only.run_hash(prompts.hashes) == gtfs_only_tweak.run_hash(prompts.hashes)

    sources, sids = _two_synth_feeds(tmp_path)
    q = Question("q-gate", "c1", "transport", "How many distinct stop IDs are present across the feeds?", "2027-05-10.", sids)
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q, sources, tmp_path, (), gtfs_only)

    # With family_gtfs=True and family_gtfs_multifeed=True, flag and gtfs_multi_* enter run_hash.
    mf_on = replace(base, answering=replace(base.answering, family_gtfs=True, family_gtfs_multifeed=True))
    mf_tweak = replace(mf_on, answering=replace(mf_on.answering, gtfs_multi_fare_words=("ticket",)))
    assert mf_on.run_hash(prompts.hashes) != gtfs_only.run_hash(prompts.hashes)
    assert mf_on.run_hash(prompts.hashes) != mf_tweak.run_hash(prompts.hashes)


def test_calendar_audit_reports_actual_nonuniform_weekday_flags(tmp_path: Path) -> None:
    st = _settings(True, True)

    # Case 1: Mon-Fri=1, Sat-Sun=0 within a month span; ref date is Friday 2027-05-14 -> next day Saturday 2027-05-15
    d1 = tmp_path / "wkday"
    d1.mkdir()
    base_tables_a = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nOP_A,Northline Coach,https://example.invalid,UTC\n",
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "SVC_A,1,1,1,1,1,0,0,20270501,20270531\n"
        ),
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS1,PIER,42.1,21.1\n",
    }
    base_tables_b = {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nOP_B,Southline Bus,https://example.invalid,UTC\n",
        "calendar.txt": (
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "SVC_B,1,1,1,1,1,0,0,20270501,20270531\n"
        ),
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS2,HUB,42.2,21.2\n",
    }
    s1 = _make_zip(d1, "SA", "alpha.zip", base_tables_a)
    s2 = _make_zip(d1, "SB", "beta.zip", base_tables_b)
    q1 = Question("q-wk", "c1", "transport", "Can these timetables be used tomorrow as well?", "Service date: 2027-05-14.", ("SA", "SB"))
    rec1 = GtfsProvider().recognize(q1, {"SA": s1, "SB": s2}, d1, (), st)
    assert rec1 is not None
    f1 = part_facts(rec1, rec1.parts[0], rec1.sure_kinds(rec1.parts[0]), None, st.answering)
    assert f1
    assert "0 active services on 2027-05-15" in f1[0].sentence
    assert "Mon,Tue,Wed,Thu,Fri (1111100)" in f1[0].sentence
    assert "saturday flag is 0" in f1[0].sentence
    assert "1111111" not in f1[0].sentence and "Mon-Sun" not in f1[0].sentence

    # Case 2: Tuesday-only=1 (0100000) with single-day span 2027-05-11 -> next day Wednesday 2027-05-12
    d2 = tmp_path / "tueonly"
    d2.mkdir()
    tue_a = dict(base_tables_a)
    tue_a["calendar.txt"] = (
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "SVC_A,0,1,0,0,0,0,0,20270511,20270511\n"
    )
    tue_b = dict(base_tables_b)
    tue_b["calendar.txt"] = (
        "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        "SVC_B,0,1,0,0,0,0,0,20270511,20270511\n"
    )
    s3 = _make_zip(d2, "SC", "gamma.zip", tue_a)
    s4 = _make_zip(d2, "SD", "delta.zip", tue_b)
    q2 = Question("q-tue", "c1", "transport", "Do these calendar timetables remain valid tomorrow?", "Service date: 2027-05-11.", ("SC", "SD"))
    rec2 = GtfsProvider().recognize(q2, {"SC": s3, "SD": s4}, d2, (), st)
    assert rec2 is not None
    f2 = part_facts(rec2, rec2.parts[0], rec2.sure_kinds(rec2.parts[0]), None, st.answering)
    assert f2
    assert "0 active services on 2027-05-12" in f2[0].sentence
    assert "Tue (0100000)" in f2[0].sentence
    assert "1111111" not in f2[0].sentence and "Mon-Sun" not in f2[0].sentence


def test_missing_required_table_in_any_feed_raises_not_recognized(tmp_path: Path) -> None:
    st = _settings(True, True)

    # 1) Feed 2 is missing stops.txt -> stop catalog must raise NotRecognized
    d_stops = tmp_path / "miss_stops"
    d_stops.mkdir()
    fa = _make_zip(d_stops, "FA", "a.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nA,Alpha,https://example.invalid,UTC\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS1,PIER,42.1,21.1\n",
        "trips.txt": "route_id,service_id,trip_id\nR1,S1,T1\n",
    })
    fb_no_stops = _make_zip(d_stops, "FB", "b.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nB,Beta,https://example.invalid,UTC\n",
        "routes.txt": "route_id,agency_id,route_short_name,route_long_name,route_type\nR2,B,R2,LINE2,3\n",
        "trips.txt": "route_id,service_id,trip_id\nR2,S2,T2\n",
    })
    q_stops = Question("q-ms", "c1", "transport", "How many distinct stop IDs exist across both feeds?", "2027-05-10.", ("FA", "FB"))
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q_stops, {"FA": fa, "FB": fb_no_stops}, d_stops, (), st)

    # 2) Feed 2 is missing both calendar.txt and calendar_dates.txt -> calendar audit must raise NotRecognized
    d_cal = tmp_path / "miss_cal"
    d_cal.mkdir()
    fc = _make_zip(d_cal, "FC", "c.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nA,Alpha,https://example.invalid,UTC\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS1,PIER,42.1,21.1\n",
        "calendar.txt": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\nS1,1,1,1,1,1,1,1,20270510,20270510\n",
    })
    fd_no_cal = _make_zip(d_cal, "FD", "d.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nB,Beta,https://example.invalid,UTC\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS2,HUB,42.2,21.2\n",
    })
    q_cal = Question("q-mc", "c1", "transport", "Are these calendar timetables still valid tomorrow?", "Service date: 2027-05-10.", ("FC", "FD"))
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q_cal, {"FC": fc, "FD": fd_no_cal}, d_cal, (), st)


def test_itinerary_respects_departure_time_and_refuses_missing_date(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path)
    st = _settings(True, True)
    ctx_date = "Operating date: 2027-05-10. Corridor: CENTRAL HUB -> EAST AIRFIELD."

    # Departures on CENTRAL HUB -> EAST AIRFIELD are 08:45, 08:55, 25:05.
    # Asking for earliest or first bus departing at or after 08:50 MUST pick 08:55, NOT 08:45!
    for qid, qtext in (
        ("q-t1", "Departing Central Hub at or after 08:50, what is the earliest bus to East Airfield?"),
        ("q-t2", "Departing Central Hub after 08:50, what is the first bus to East Airfield?"),
    ):
        q = Question(qid, "c1", "transport", qtext, ctx_date, sids)
        rec = GtfsProvider().recognize(q, sources, tmp_path, (), st)
        assert rec is not None
        facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
        assert facts and "08:55:00" in facts[0].sentence and "09:25:00" in facts[0].sentence
        assert "08:45:00" not in facts[0].sentence

    # Date-dependent itinerary question with NO date anywhere -> NotRecognized (never invent earliest calendar date!)
    q_nodate_itin = Question(
        "q-nd1", "c1", "transport",
        "Departing Central Hub at or after 08:50, what is the earliest bus to East Airfield?",
        "Corridor: CENTRAL HUB -> EAST AIRFIELD.",
        sids,
    )
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q_nodate_itin, sources, tmp_path, (), st)

    # Date-dependent calendar question with NO date anywhere -> NotRecognized
    q_nodate_cal = Question(
        "q-nd2", "c1", "transport",
        "Are these calendar timetables still valid tomorrow?",
        "Two operator timetable archives.",
        sids,
    )
    with pytest.raises(NotRecognized):
        GtfsProvider().recognize(q_nodate_cal, sources, tmp_path, (), st)


def test_route_catalog_when_feed1_already_covers_all_routes(tmp_path: Path) -> None:
    st = _settings(True, True)
    d = tmp_path / "subset"
    d.mkdir()
    s1 = _make_zip(d, "R1", "full.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nA,Alpha,https://example.invalid,UTC\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS1,PIER,42.1,21.1\n",
        "routes.txt": (
            "route_id,agency_id,route_short_name,route_long_name,route_type\n"
            "L10,A,L10,LINE TEN,3\nL12,A,L12,LINE TWELVE,3\nL20,A,L20,LINE TWENTY,3\n"
        ),
    })
    s2 = _make_zip(d, "R2", "sub.zip", {
        "agency.txt": "agency_id,agency_name,agency_url,agency_timezone\nB,Beta,https://example.invalid,UTC\n",
        "stops.txt": "stop_id,stop_name,stop_lat,stop_lon\nS1,PIER,42.1,21.1\n",
        "routes.txt": (
            "route_id,agency_id,route_short_name,route_long_name,route_type\n"
            "L12,B,L12,LINE TWELVE,3\n"
        ),
    })
    q = Question("q-rfull", "c1", "transport", "Is the first operator feed enough to cover all distinct routes?", "2027-05-10.", ("R1", "R2"))
    rec = GtfsProvider().recognize(q, {"R1": s1, "R2": s2}, d, (), st)
    assert rec is not None
    facts = part_facts(rec, rec.parts[0], rec.sure_kinds(rec.parts[0]), None, st.answering)
    assert facts
    assert "covers all 3 distinct route_ids (yes)" in facts[0].sentence
    assert "0 additional route_ids" in facts[0].sentence
    assert "not enough" not in facts[0].sentence.lower()


def test_the_multi_feed_way_names_itself_for_the_list_of_program_providers(tmp_path: Path) -> None:
    sources, sids = _two_synth_feeds(tmp_path)
    st = _settings(True)
    q = Question("q-name", "c1", "transport", "Combining both stop tables yields 6 rows. How many distinct stop IDs are present, and is that the physical stop count?",
                 "Two operator GTFS packages for 10 May 2027.", sids)
    rec = GtfsProvider().recognize(q, sources, tmp_path, (), st)
    assert rec is not None and rec.program_name == "gtfs_multifeed"
