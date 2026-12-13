"""Phase 6 asks with a template of the part instead of an example with letters (measurement of 30.11.2026)."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from answering.answerfixtures import run_settings
from sql.test_sql_choose_links import LEXICON, PARKS, _limits, _offer, _question
from sql.test_sql_plan_d4 import _make_session_db

from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.understanding import Filter, Part, Period, Understanding
from genai_skopje.sql import choose_links as phases


def _template(session, reading: Understanding, parts: list[int]) -> dict:
    relation = next(item for item in _offer(session, reading, top_tables=10).relations if item.name == "parks")
    chosen = Understanding(tuple(replace(part, table="parks") for part in reading.parts), reading.answer_type)
    offers = phases.offer_columns(session, chosen, {index: relation for index in range(1, 4)}, _question(), LEXICON,
                                  _limits())
    text = phases._render_columns(chosen, offers, parts)
    return json.loads(text.splitlines()[-1])


def test_the_template_has_the_parts_and_the_filters_offered(tmp_path: Path) -> None:
    many = Understanding((
        Part("SUM", "benches", "park", filters=(Filter("district", "Centar"),)),
        Part("COUNT", "parks", "park", filters=(Filter("opened", period=Period("2015-01-01", "2015-12-31")),)),
        Part("COUNT", "parks", "park")), "count")
    with _make_session_db(tmp_path, {"parks.csv": PARKS}) as session:
        assert _template(session, many, [1, 2, 3]) == {"parts": [
            {"part": 1, "measure": "none", "entity": "none",
             "filters": [{"filter": 1, "column": "none", "value": "none"}]},
            {"part": 2, "measure": "none", "entity": "none", "filters": [{"filter": 1, "column": "none"}]},
            {"part": 3, "measure": "none", "entity": "none", "filters": []}]}
        # Only the parts asked again are in the template.
        assert [item["part"] for item in _template(session, many, [2])["parts"]] == [2]


def test_the_system_prompt_has_no_example_with_letters() -> None:
    system = load_prompts().fill("choose_columns_system")
    assert '"measure": "A"' not in system and '"value": "A"' not in system
    assert not re.search(r'"(column|value|measure|entity)": "[A-Z]"', system)
    assert "One entry for every listed part and one for every listed filter" in system


def test_without_the_setting_the_phase_prompts_are_not_hashed() -> None:
    settings = run_settings(agent=True, sql_agent=True, sql_understand=True)
    assert settings.answering.sql_choose_links is False
    hashes = dict(load_prompts().hashes)
    assert not {"choose_columns", "choose_columns_system"} & set(settings.prompt_hashes(hashes))
