"""One shared invented mini feed for the tests of the GTFS family (30.11.2026): three stations on two levels, pathways
(a one-way one, one of time 0, an elevator and stairs), a calendar with one added and one removed day, a trip that ends
past 24:00 in a zone with summer time, and one in-seat transfer with an empty min_transfer_time. Every id, name,
coordinate and date is invented. It can be written as one zip or as separate .txt sources."""

import hashlib
import io
import zipfile
from pathlib import Path

from genai_skopje.dataset import Source

TEXTS = {
    "agency": "agency_id,agency_name,agency_url,agency_timezone\nAG,Mini Transit,http://mini.example,Europe/Berlin\n",
    "routes": "route_id,agency_id,route_short_name,route_long_name,route_type\nRX,AG,X1,Crosstown,3\n",
    "calendar": "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
                "WD,1,1,1,1,1,0,0,20260101,20261229\n",
    # 2026-04-04 is a Saturday (added), 2026-04-06 a Monday (removed).
    "calendar_dates": "service_id,date,exception_type\nWD,20260404,1\nWD,20260406,2\n",
    "trips": "route_id,service_id,trip_id,trip_headsign\nRX,WD,TX1,North\nRX,WD,TX2,South\n",
    "stops": "stop_id,stop_code,stop_name,stop_lat,stop_lon,location_type,parent_station,level_id\n"
             "SA,0042,Alder Hall,41.0000,21.0000,1,,\n"
             "EA1,,Alder East Entrance,41.0003,21.0000,2,SA,L0\n"
             "NA1,,Alder Node,41.0001,21.0000,3,SA,L0\n"
             "PA1,,Alder Main Platform,41.0001,21.0001,0,SA,L1\n"
             "SB,,Birch Square,41.0100,21.0100,1,,\n"
             "EB1,,Birch East Entrance,41.0101,21.0100,2,SB,L0\n"
             "PB1,,Birch Main Platform,41.0100,21.0101,0,SB,L1\n"
             "SC,,Cedar Gate,41.0200,21.0200,1,,\n"
             "PC1,,Cedar Main Platform,41.0200,21.0201,0,SC,L1\n",
    "levels": "level_id,level_index,level_name\nL0,0,Street\nL1,-1,Under\n",
    "pathways": "pathway_id,from_stop_id,to_stop_id,pathway_mode,is_bidirectional,traversal_time\n"
                "WA1,EA1,NA1,1,0,30\nWA2,NA1,PA1,2,1,40\nWA3,NA1,PA1,5,1,70\nWB1,EB1,PB1,1,1,0\n",
    "stop_times": "trip_id,stop_sequence,stop_id,arrival_time,departure_time\n"
                  "TX1,1,PA1,,23:50:00\nTX1,2,PB1,25:10:00,25:10:00\n"
                  "TX2,1,PB1,08:00:00,08:00:00\nTX2,2,PC1,08:30:00,\n",
    "transfers": "from_stop_id,to_stop_id,from_trip_id,to_trip_id,transfer_type,min_transfer_time\n"
                 "PB1,PB1,TX1,TX2,4,\n",
}
NAME = "mini_feed.zip"


def zip_bytes(texts: dict[str, str] | None = None, prefix: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as package:
        for stem, text in (TEXTS if texts is None else texts).items():
            package.writestr(f"{prefix}{stem}.txt", text)
    return buffer.getvalue()


def write_source(data_dir: Path, source_id: str, name: str, raw: bytes) -> Source:
    full = data_dir / "sources" / f"{source_id}__{name}"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(source_id, f"sources/{source_id}__{name}", "test", name, "pub", "CC0", len(raw),
                  hashlib.sha256(raw).hexdigest())


def zip_manifest(data_dir: Path, name: str = NAME, source_id: str = "SZ",
                 texts: dict[str, str] | None = None) -> dict[str, Source]:
    return {source_id: write_source(data_dir, source_id, name, zip_bytes(texts))}


def loose_manifest(data_dir: Path, texts: dict[str, str] | None = None) -> dict[str, Source]:
    return {f"SL{number}": write_source(data_dir, f"SL{number}", f"{stem}.txt", text.encode())
            for number, (stem, text) in enumerate((TEXTS if texts is None else texts).items(), start=1)}
