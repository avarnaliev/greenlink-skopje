"""An invented feed for the trips and the stations a Context binds by a label (1.12.2026): a station with rail platforms,
a bus stop and a lift; trips on two services; a transfer with an empty and one with a zero minimum time."""

from genai_skopje.answering.config import load_answering_settings
from genai_skopje.gtfs.facts import Feed
from gtfs.minifeed import TEXTS

CFG = load_answering_settings()
STOPS = """stop_id,stop_name,stop_lat,stop_lon,location_type,parent_station,wheelchair_boarding,platform_code
SH,Hill Road,41.0000,21.0000,1,,2,
PH1,Hill Road Rail One,41.0001,21.0001,0,SH,,1
PH2,Hill Road Rail Two,41.0001,21.0002,0,SH,1,2
BH1,Hill Road Bus Stop,41.0002,21.0001,0,SH,0,B
LH1,Hill Road Lift 1,41.0002,21.0002,3,SH,,
SB,Birch Square,41.0100,21.0100,1,,,
PB1,Birch Main Platform,41.0100,21.0101,0,SB,,
SC,Cedar Gate,41.0200,21.0200,1,,,
PC1,Cedar Main Platform,41.0200,21.0201,0,SC,,
"""
CALENDAR = ("service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WD,1,1,1,1,1,0,0,20260101,20261229\nWE,0,0,0,0,0,1,1,20260101,20261229\n")
TRIPS = """route_id,service_id,trip_id,trip_headsign,bikes_allowed,wheelchair_accessible
RX,WD,K1,North,1,2
RX,WD,K2,South,,
RX,WD,N1,East,2,1
RX,WD,N2,West,0,0
RX,WE,M1,Up,,
"""
STOP_TIMES = """trip_id,stop_sequence,stop_id,arrival_time,departure_time
K1,1,PH1,,08:00:00
K1,2,PC1,09:30:00,09:30:00
K2,1,PH1,,23:50:00
K2,2,PB1,25:10:00,25:10:00
N1,1,PB1,07:00:00,07:00:00
N1,2,PH1,07:55:00,07:56:00
N2,1,PH1,08:00:00,08:05:00
N2,2,PC1,08:30:00,08:30:00
M1,1,PB1,10:00:00,10:00:00
M1,2,PC1,10:20:00,10:20:00
"""
TRANSFERS = """from_stop_id,to_stop_id,from_trip_id,to_trip_id,transfer_type,min_transfer_time
PH1,PH1,N1,N2,4,
PH1,PH1,N2,K1,2,0
"""
FEED = Feed.from_csv_texts({**TEXTS, "stops": STOPS, "calendar": CALENDAR, "trips": TRIPS, "stop_times": STOP_TIMES,
                            "transfers": TRANSFERS})
CONTEXT = ("Detour run: trip K1, service day 2026-03-30. Night run: trip K2, service day 2026-03-31 (Tuesday). "
           "Linked runs N1 -> N2 at Hill Road. Spare link N2 to K1 at Hill Road. Rainy run: trip M1.")
