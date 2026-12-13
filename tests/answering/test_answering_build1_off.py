"""Build 1 (28.11.2026) with the understanding phase of package D1 off: on the scenarios of package B's off guard, with
the switches of packages B and B2 at their defaults, the prompts, the answer, the counters and the hashes of the SQL
route are those of 2a3cf6f, the tip of package B2 before the merge. The digests below were computed at 2a3cf6f, in an
export outside the repository, by digest() with the same scenarios and the same fake server. Invented sources and
questions."""

from pathlib import Path

import pytest

from answering.test_answering_pkg_b_off import SCENARIOS, digest, seen
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

# Computed at 2a3cf6f (28.11.2026) with the scenarios of test_answering_pkg_b_off and that commit's default settings.
B2 = {
    "count_and_share_of_a_whole": "a5b85a2f183ea8ac27aec51ef397b606ec55200fab92eef8a98c32ce7279d2a0",
    "dates_typo_share_give_up": "944dd78dd6fedb8d69a6e0092898e75b075586f4917515a0cc912279c69c1e8d",
    "fraction_for_a_count": "d1f4c515096e776c64b5c996ae86916aa942365ab6d3df22fc594956f6761831",
    "number_computed_in_text": "6ab967fdb4c3d8396e14c1fb2db1230e3a285a39a6f279054417944b4a7a5da8",
}
# The two ways to switch the understanding phase off.
D1_OFF = {"sql_understand_false": {"sql_understand": False},
          "understand_mode_off": {"sql_understand": True, "understand_mode": "off"}}


@pytest.mark.parametrize("off", sorted(D1_OFF))
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_guard_with_the_understanding_off_the_route_is_that_of_package_b2(tmp_path: Path, fake: FakeServer,
                                                                         name: str, off: str) -> None:
    # Guard test: with D1 off, nothing differs from 2a3cf6f.
    assert digest(tmp_path, fake, name, **D1_OFF[off]) == B2[name]


@pytest.mark.parametrize("off", sorted(D1_OFF))
def test_guard_with_the_understanding_off_the_two_part_scenario_keeps_the_expected_answer_of_every_part(
        tmp_path: Path, fake: FakeServer, off: str) -> None:
    # Guard test: the guard above covers the line of package B2, not only scenarios it never touches.
    found = seen(tmp_path, fake, "count_and_share_of_a_whole", **D1_OFF[off])
    assert "Expected answer: integer count; percentage" in found
    assert "Understanding of the question" not in found
