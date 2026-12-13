"""Synthetic 4-table relational/graph SQLite fixture for relstore tests.

Uses an independent 4-table layout (`assets`, `asset_links`, `inspections`, `meta_crs`) with explicit foreign keys,
extra non-JSON columns, non-standard column ordering, and ordinary English property keys.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from genai_skopje.answering.config import RunSettings, load_run_settings
from genai_skopje.dataset import Question, Source


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_settings(tmp_path: Path, **overrides: object) -> RunSettings:
    lines = ["[answering]", "family_relstore = true"]
    for k, v in overrides.items():
        if isinstance(v, bool):
            lines.append(f"{k} = {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k} = {v}")
        elif isinstance(v, str):
            lines.append(f"{k} = {json.dumps(v)}")
        elif isinstance(v, list):
            lines.append(f"{k} = {json.dumps(v)}")
    cfg = tmp_path / "relstore_test.toml"
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_run_settings(cfg)


def build_synthetic_yard(
    tmp_path: Path,
    *,
    crs_code: str | None = "EPSG:32633",
    extra_rows: int = 0,
) -> tuple[Path, dict[str, Source], tuple[str, ...]]:
    """Builds a 4-table synthetic shipyard SQLite database with explicit FKs, extra columns, and companion docs."""
    data_dir = tmp_path / "data"
    src_dir = data_dir / "sources"
    src_dir.mkdir(parents=True, exist_ok=True)
    db_path = src_dir / "shipyard_registry.sqlite"

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        # 6 columns, non-standard order: JSON payload first, PK in middle, extra unindexed text & int columns
        conn.execute(
            "CREATE TABLE assets ("
            "payload TEXT NOT NULL, "
            "asset_code TEXT, "
            "asset_id TEXT PRIMARY KEY, "
            "remarks TEXT, "
            "revision INTEGER NOT NULL, "
            "kind_tags TEXT NOT NULL)"
        )
        # Explicit foreign keys, dst before src, extra text comment & numeric weight, PK last
        conn.execute(
            "CREATE TABLE asset_links ("
            "rel_label TEXT NOT NULL, "
            "dst_asset TEXT NOT NULL REFERENCES assets(asset_id), "
            "src_asset TEXT NOT NULL REFERENCES assets(asset_id), "
            "comment TEXT, "
            "weight REAL, "
            "conn_id TEXT PRIMARY KEY)"
        )
        # Extra 4th domain table ignored by property-graph schema discovery
        conn.execute(
            "CREATE TABLE inspections ("
            "insp_id INTEGER PRIMARY KEY, "
            "asset_id TEXT NOT NULL REFERENCES assets(asset_id), "
            "checked_on TEXT NOT NULL, "
            "outcome TEXT NOT NULL)"
        )
        # Metadata table with value column before key PK
        conn.execute(
            "CREATE TABLE meta_crs ("
            "setting_val TEXT NOT NULL, "
            "setting_key TEXT PRIMARY KEY)"
        )
        conn.execute("CREATE UNIQUE INDEX uq_assets_code ON assets(asset_code)")
        conn.execute("CREATE INDEX idx_links_rel ON asset_links(rel_label)")

        rows = [
            # Cranes (4 records: 3 numeric mass_kg -> 14.5 + 10.5 + 25.0 = 50.0, mean = 16.67, min = 10.5, max = 25.0; 1 NULL)
            # Also 2 equally populated span columns (span_m & aux_span_m) to test ambiguity rejection!
            ("A1", "CRN-101", ["Machine", "Crane"], {
                "yard_label": "Slipway Four",
                "mass_kg": 14.5,
                "mass_kg_unit": "t",
                "span_m": 22.0,
                "aux_span_m": 24.0,
                "grade": "A",
                "status": "active",
                "built_on": "1998-09-12",
                "inspected_on": "2024-03-15",
                "coord_x": 500020.0,
                "coord_y": 5500020.0,
                "extent_rect": [500010.0, 5500010.0, 500030.0, 5500030.0],
            }),
            ("A2", "CRN-102", ["Machine", "Crane"], {
                "mass_kg": 10.5,
                "span_m": 18.0,
                "aux_span_m": 19.0,
                "grade": "B",
                "status": "active",
                "coord_x": 500200.0,
                "coord_y": 5500200.0,
                "extent_rect": [500190.0, 5500190.0, 500210.0, 5500210.0],
            }),
            ("A3", "CRN-103", ["Machine", "Crane"], {
                "mass_kg": None,
                "span_m": 15.0,
                "aux_span_m": 16.0,
                "grade": "A",
                "status": "idle",
                "coord_x": 500220.0,
                "coord_y": 5500200.0,
            }),
            ("A4", "CRN-104", ["Machine", "Crane"], {
                "mass_kg": 25.0,
                "span_m": 30.0,
                "aux_span_m": 31.0,
                "grade": "C",
                "status": "active",
                "coord_x": 500300.0,
                "coord_y": 5500300.0,
            }),
            # Beacons linked from Cranes via USES_BEACON (B1 shared by A1 & A2; B2 shared by A2 & A4)
            ("B1", "bcn:unit/701", ["Beacon"], {"band": "vhf"}),
            ("B2", "bcn:unit/702", ["Beacon"], {"band": "uhf"}),
            # Berths with categorical sector breakdown (north=3, south=2, east=1) and signal flags
            ("D1", "brt:bay/1", ["Berth"], {"sector": "north", "signal_flag": "amber_flash"}),
            ("D2", "brt:bay/2", ["Berth"], {"sector": "north"}),
            ("D3", "brt:bay/3", ["Berth"], {"sector": "north"}),
            ("D4", "brt:bay/4", ["Berth"], {"sector": "south", "signal_flag": "amber_flash"}),
            ("D5", "brt:bay/5", ["Berth"], {"sector": "south", "signal_flag": "amber_flash"}),
            ("D6", "brt:bay/6", ["Berth"], {"sector": "east", "status": "active"}),
            # Depot point at (500320, 5500420) -> 2D distance to A1 (500020, 5500020) is hypot(300, 400) = 500.0 m
            ("P1", "dep:bay/8842", ["Depot"], {
                "status": "active",
                "coord_x": 500320.0,
                "coord_y": 5500420.0,
            }),
            # Basins with rectangular extents: Z1 = 400 x 250 = 100,000 m2 = 10.00 ha; Z2 = 200 x 150 = 30,000 m2 = 3.00 ha
            ("Z1", "bsn:zone/510", ["Basin"], {
                "extent_rect": [500000.0, 5500000.0, 500400.0, 5500250.0],
            }),
            ("Z2", "bsn:zone/520", ["Basin"], {
                "west": 501000.0, "south": 5501000.0, "east": 501200.0, "north": 5501150.0,
            }),
            # 3D canopy panels on A2: two 10x10 plan (100 m2) planes sloped 36.87 deg (3D=125 m2 each)
            # Panel 1 has a 2x2 plan hole (2D=4 m2, 3D=5 m2) via arbitrary link name RING_BETA (no "hole"/"inner" word!)
            # Net totals: 3D = 245.0 m2, 2D = 196.0 m2
            ("S1", "CRN-102_p1", ["PanelNode"], {"panel_group": "CanopyPlate"}),
            ("S2", "CRN-102_p2", ["PanelNode"], {"panel_group": "CanopyPlate"}),
            ("S3", "CRN-102_p3", ["PanelNode"], {"panel_group": "SideFrame"}),
            ("M1", "CRN-102_m1", ["ShellMesh"], {"seq": 1}),
            ("M2", "CRN-102_m2", ["ShellMesh"], {"seq": 2}),
            ("R1A", "CRN-102_r1a", ["LoopXYZ"], {
                "mesh_xyz": "0 0 10 10 0 10 10 10 17.5 0 10 17.5 0 0 10",
            }),
            ("R1B", "CRN-102_r1b", ["LoopXYZ"], {
                "mesh_xyz": "2 2 11.5 4 2 11.5 4 4 13.0 2 4 13.0 2 2 11.5",
            }),
            ("R2A", "CRN-102_r2a", ["LoopXYZ"], {
                "mesh_xyz": "0 0 10 10 0 10 10 10 17.5 0 10 17.5 0 0 10",
            }),
        ]

        for i in range(extra_rows):
            rows.append((f"X{i}", f"EXT-{i}", ["Spare"], {"qty": i}))

        conn.executemany(
            "INSERT INTO assets (payload, asset_code, asset_id, remarks, revision, kind_tags) VALUES (?, ?, ?, ?, ?, ?)",
            ((json.dumps(props), code, aid, f"note-{aid}", 1, json.dumps(lbls)) for aid, code, lbls, props in rows),
        )

        # (rel_label, dst_asset, src_asset, comment, weight, conn_id)
        links = [
            ("USES_BEACON", "B1", "A1", "primary", 1.0, "L1"),
            ("USES_BEACON", "B1", "A2", "primary", 1.0, "L2"),
            ("USES_BEACON", "B2", "A2", "backup", 0.5, "L3"),
            ("USES_BEACON", "B2", "A4", "primary", 1.0, "L4"),
            ("HAS_PANEL", "S1", "A2", "deck", 1.0, "L5"),
            ("HAS_PANEL", "S2", "A2", "deck", 1.0, "L6"),
            ("HAS_PANEL", "S3", "A2", "side", 1.0, "L7"),
            ("HAS_SHELL", "M1", "S1", "mesh", 1.0, "L8"),
            ("HAS_SHELL", "M2", "S2", "mesh", 1.0, "L9"),
            ("RING_ALPHA", "R1A", "M1", "loop", 1.0, "L10"),
            ("RING_BETA", "R1B", "M1", "loop", 1.0, "L11"),
            ("RING_ALPHA", "R2A", "M2", "loop", 1.0, "L12"),
        ]
        conn.executemany(
            "INSERT INTO asset_links (rel_label, dst_asset, src_asset, comment, weight, conn_id) VALUES (?, ?, ?, ?, ?, ?)",
            links,
        )

        conn.execute(
            "INSERT INTO inspections (insp_id, asset_id, checked_on, outcome) VALUES (1, 'A1', '2024-03-15', 'pass')"
        )
        if crs_code is not None:
            conn.execute("INSERT INTO meta_crs (setting_val, setting_key) VALUES (?, ?)", (json.dumps(crs_code), "grid_srs"))
        conn.execute("INSERT INTO meta_crs (setting_val, setting_key) VALUES (?, ?)", (json.dumps("Shipyard fixture"), "label"))
        conn.commit()

    guide_path = src_dir / "YardNotes.md"
    guide_path.write_text(
        f"# Shipyard dataset notes\n\nProjected grid: {crs_code or 'unassigned'}.\n",
        encoding="utf-8",
    )
    meta_doc_path = src_dir / "GridInfo.json"
    meta_doc_path.write_text(
        json.dumps({"grid": {"declared": crs_code or "none"}, "total": len(rows)}),
        encoding="utf-8",
    )

    s_db = Source("S_DB", "sources/shipyard_registry.sqlite", "S", "shipyard_registry.sqlite", "Test", "MIT",
                  db_path.stat().st_size, _sha256(db_path))
    s_guide = Source("S_GUIDE", "sources/YardNotes.md", "S", "YardNotes.md", "Test", "MIT",
                     guide_path.stat().st_size, _sha256(guide_path))
    s_meta = Source("S_META", "sources/GridInfo.json", "S", "GridInfo.json", "Test", "MIT",
                    meta_doc_path.stat().st_size, _sha256(meta_doc_path))
    sources = {s_db.source_id: s_db, s_guide.source_id: s_guide, s_meta.source_id: s_meta}
    return data_dir, sources, (s_db.source_id, s_guide.source_id, s_meta.source_id)


def make_question(qid: str, text: str, context: str, sids: tuple[str, ...]) -> Question:
    return Question(qid, "C1", "Test", text, context, sids)
