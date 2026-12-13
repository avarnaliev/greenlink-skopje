"""An invented inventory of lamp posts for the inventory family tests (K19, 1.12.2026): 24 records, flat, with a key
(Asset_no), a text key (Ref_code), text fields (Kind, Ward, Cond, Memo), numbers (Hgt_m, Wid_m), a code (Band) and an
internal row id (_row). The values were made up for these tests and mean nothing."""

import json
from pathlib import Path

from answering.answerfixtures import run_settings
from genai_skopje.dataset import Question, Source
from genai_skopje.inventory.entities import Entities, part_entities, read_entities
from genai_skopje.inventory.schema import Inventory, build_inventory
from genai_skopje.inventory.provider import InventoryProvider
from packing.packingfixtures import data_folder

NBSP = " "
# Kind, Ward, Hgt_m, Wid_m, Band, Cond, Memo for the records 1..24 (Asset_no = number + 4, _row = number).
ROWS = [
    ("Lantern", "Riverside", 4.5, 0.2, 1, "Sound", "Checked"),
    ("Lantern", "Riverside", 5.0, 0.2, 1, "Worn", "Checked"),
    ("Lantern", "Hilltop", 0, 0.3, 0, "", "Repaint"),
    ("Bollard", "Riverside", 1.0, 0, 2, "Sound", "Checked"),
    ("Bollard", "Hilltop", 1.0, 0, 2, "   ", ""),
    ("Bollard", "Hilltop", None, 0, 2, None, None),
    ("Pillar", "Hilltop", 2.5, 0.5, 3, "Worn", "Checked"),
    ("Pillar", "Marketplace", 2.5, 0.5, 3, "Sound", "Checked"),
    ("Pillar", "Marketplace", 0, 0.5, 0, "Sound", "Checked"),
    ("Lantern", "Marketplace", 6.0, 0.25, 1, "Worn", "Checked"),
    ("Lantern", "Marketplace", 4.0, 0, 1, " ", None),
    ("Lantern", "Riverside", 3.5, 0.2, 4, "Sound", "Checked"),
    ("Bollard", "Marketplace", 0.5, 0, 2, "Sound", "Checked"),
    ("Bollard", "Riverside", 0, 0, 0, None, None),
    ("Pillar", "Riverside", 3.0, 0.5, 3, "", "  "),
    ("Pillar", "Hilltop", 3.0, 0.75, 3, "Sound", "Checked"),
    ("Lantern", "Hilltop", 5.5, 0.2, 1, "Worn", "Checked"),
    ("Lantern", "Hilltop", 4.0, 0.2, 1, "Sound", "Checked"),
    ("Bollard", "Marketplace", 1.5, 0, 2, NBSP, "Checked"),
    ("Bollard", "Riverside", 1.5, 0, 2, "Sound", "Checked"),
    ("Pillar", "Marketplace", 2.0, 0.5, 3, "Sound", "Checked"),
    ("Pillar", "Hilltop", None, 0.5, 3, "Worn", "Checked"),
    ("Lantern", "Riverside", 4.5, 0.2, 1, "Sound", "Checked"),
    ("Lantern", "Marketplace", 5.0, 0.3, 1, "Worn", "Checked"),
]
CODE_DOC = ("Analysis notes for the lamp post export.\n\nBand codes: 0 = new, 1 = sound, 2 = worn, 3 = failed, "
            "4 = removed.\nThe Cond field is typed by hand and may hold only spaces.\n")
META = {"success": True, "result": {"title": "Lamp post inventory", "notes": "A list of lamp posts kept by the "
        "street office. Heights are in metres.", "resources": [{"name": "posts", "total_record_count": 26}]}}


def records(overrides: dict[int, dict] | None = None) -> list[dict]:
    found = []
    for number, (kind, ward, height, width, band, cond, memo) in enumerate(ROWS, 1):
        found.append({"Asset_no": number + 4, "Ref_code": f"LP-{number:03d}", "Kind": kind, "Ward": ward,
                      "Hgt_m": height, "Wid_m": width, "Band": band, "Cond": cond, "Memo": memo, "_row": number}
                     | (overrides or {}).get(number, {}))
    return found


def settings(**answering: object):
    return run_settings(**({"family_inventory": True} | answering))


def inventory(rows: list[dict] | None = None, **answering: object) -> Inventory:
    cfg = settings(**answering).answering
    return build_inventory(rows or records(), cfg.inventory_code_max_values, cfg.inventory_key_words)


def entities(inv: Inventory, part: str, whole: str | None = None, **answering: object) -> Entities:
    cfg = settings(**answering).answering
    return part_entities(inv, part, read_entities(inv, whole or part, cfg), cfg)


def question(text: str, source_ids: tuple[str, ...] = ("DATA", "META", "DOC"), context: str = "") -> Question:
    return Question("q1", "case", "domain", text, context, source_ids)


def folder(root: Path, data: object = None, meta: object = META, doc: str | None = CODE_DOC,
           extra: dict[str, tuple[str, bytes]] | None = None) -> tuple[Path, dict[str, Source]]:
    files: dict[str, tuple[str, bytes]] = {"DATA": ("posts.json", json.dumps(records() if data is None else data)
                                                    .encode("utf-8"))}
    if meta is not None:
        files["META"] = ("posts_meta.json", json.dumps(meta).encode("utf-8"))
    if doc is not None:
        files["DOC"] = ("conventions.md", doc.encode("utf-8"))
    return data_folder(root, files | (extra or {}))


def recognized(root: Path, text: str, **kwargs: object):
    data_dir, sources = folder(root, **kwargs)
    return InventoryProvider().recognize(question(text), sources, data_dir, (), settings())
