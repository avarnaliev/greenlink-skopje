"""Package D1's settings (25.11.2026): the switch sql_understand, and understand_lexicon, the lexicon file (empty: the
package's), read and checked when the phase can run and counted in the run line's hashes. With the switch off, the
prompts, the answer, the calls, the tokens, the counters and the hashes of the SQL route are those of 89f3ed4, the base
of the package: the digests below were computed at 89f3ed4 with the scenarios of package B's guard and the same fake
server. Invented sources and questions."""

import hashlib
from importlib import resources
from pathlib import Path

import pytest

import answering.test_answering_pkg_b_off as pkg_b
import answering.test_understanding_call as call_tests
from answering.answerfixtures import run_settings
from genai_skopje.answering.config import load_answering_settings, load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.config import ConfigError
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

# Computed at 89f3ed4 (25.11.2026) by package B's digest() with the base's default settings.
BASE = {
    "dates_typo_share_give_up": "944dd78dd6fedb8d69a6e0092898e75b075586f4917515a0cc912279c69c1e8d",
    "fraction_for_a_count": "d1f4c515096e776c64b5c996ae86916aa942365ab6d3df22fc594956f6761831",
    "number_computed_in_text": "6ab967fdb4c3d8396e14c1fb2db1230e3a285a39a6f279054417944b4a7a5da8",
}
PACKAGE_LEXICON = resources.files("genai_skopje.answering").joinpath("lexicon.toml").read_bytes()


@pytest.mark.parametrize("name", sorted(BASE))
def test_guard_with_the_switch_off_the_route_is_that_of_the_base(tmp_path: Path, fake: FakeServer,
                                                                 name: str) -> None:
    # Guard test: with sql_understand = false nothing differs from 89f3ed4.
    assert pkg_b.digest(tmp_path, fake, name, sql_understand=False, sql_share_denominator_fix=False) == BASE[name]


@pytest.mark.parametrize("name", sorted(BASE))
def test_with_the_switch_on_each_scenario_differs_by_the_understanding_call(tmp_path: Path, fake: FakeServer,
                                                                           name: str) -> None:
    # The guard above checks the switch, not scenarios it never touches.
    found = pkg_b.seen(tmp_path, fake, name, sql_understand=True)

    assert "Operations and the words of the question that signal them" in found
    assert hashlib.sha256(found.encode("utf-8")).hexdigest() != BASE[name]


def _local(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.local.toml"
    path.write_text(f"[answering]\n{text}\n", encoding="utf-8")
    return path


def _lexicon_file(tmp_path: Path, old: bytes = b"", new: bytes = b"") -> Path:
    path = tmp_path / "my_lexicon.toml"
    path.write_bytes(PACKAGE_LEXICON.replace(old, new, 1))
    return path


def test_the_lexicon_is_the_package_s_by_default() -> None:
    assert load_answering_settings().understand_lexicon == ""


def test_a_lexicon_file_of_the_settings_is_used_by_the_route(tmp_path: Path, fake: FakeServer) -> None:
    path = _lexicon_file(tmp_path, b'AVG = ["average", "mean"]', b'AVG = ["average", "mean", "typical"]')

    _, _, bodies = call_tests._run(tmp_path, fake, call_tests._sql(call_tests.READING), *call_tests.SQL_REPLIES,
                                   sql_understand=True, understand_lexicon=str(path))

    assert "AVG: average, mean, typical" in bodies[0]["messages"][1]["content"]


def test_a_damaged_lexicon_is_refused_when_the_phase_can_run_and_not_read_when_it_cannot(tmp_path: Path) -> None:
    broken = _lexicon_file(tmp_path, b"[ops]", b"[ops")

    with pytest.raises(ConfigError, match="not valid TOML"):
        load_answering_settings(_local(tmp_path, f"sql_understand = true\nunderstand_lexicon = '{broken}'"))
    with pytest.raises(ConfigError, match="cannot be read"):
        load_answering_settings(_local(tmp_path, f"sql_understand = true\nunderstand_lexicon = '{tmp_path / 'no'}'"))
    off = load_answering_settings(_local(tmp_path, f"sql_understand = false\nunderstand_lexicon = '{broken}'"))
    assert off.understand_lexicon == str(broken)
    with pytest.raises(ConfigError, match="understand_lexicon must be text"):
        load_answering_settings(_local(tmp_path, "understand_lexicon = 3"))


def test_the_lexicon_counts_in_the_run_s_hashes_only_when_the_phase_can_run(tmp_path: Path) -> None:
    hashes = load_prompts().hashes
    mine = _lexicon_file(tmp_path, b'AVG = ["average", "mean"]', b'AVG = ["average"]')
    on = load_run_settings(_local(tmp_path, "agent = true\nsql_agent = true\nsql_understand = true")).prompt_hashes(
        hashes)
    other = load_run_settings(_local(tmp_path, f"agent = true\nsql_agent = true\nsql_understand = true\n"
                                               f"understand_lexicon = '{mine}'")).prompt_hashes(hashes)
    off = run_settings(agent=True, sql_agent=True, sql_understand=False).prompt_hashes(hashes)

    assert on["understand_lexicon"] == hashlib.sha256(PACKAGE_LEXICON).hexdigest()
    assert other["understand_lexicon"] == hashlib.sha256(mine.read_bytes()).hexdigest()
    assert "understand_lexicon" not in off
