"""Guard tests for package D1-P ("off / single = base", 27.11.2026).

Proves that:
1. With `sql_understand = false` OR `sql_understand = true, understand_mode = "off"`, the full `/api/chat`
   request bodies (`model`, `messages`, `stream`, `think`, `format`, `keep_alive`, `options`), answers, calls,
   tokens, counters, and hashes of the SQL route match the base digests bit-for-bit.
2. With `sql_understand = true, understand_mode = "single"`, the full `/api/chat` request bodies (including
   `format`, `options.num_predict`, `temperature`, `seed`, `num_ctx`, and `think`), answers, calls, tokens,
   counters, and hashes match monolithic D1 bit-for-bit, and editing subphase prompts leaves `run_hash` unchanged.
Synthetic sources and questions only.
"""

import hashlib
import json
from pathlib import Path

import pytest

import answering.test_answering_pkg_b_off as pkg_b
import answering.test_answering_pkg_d1_off as pkg_d1
import answering.test_understanding_call as call_tests
from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import UNDERSTAND_SUBPHASE_PROMPTS, load_prompts
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture

OFF_FULL_BODY_DIGESTS = {
    "dates_typo_share_give_up": "3156618ec6398cc4a56a45c088286516501369cddc97b2b534cfab73869c4f86",
    "fraction_for_a_count": "55db13dcdb0c39539acd277e6c3179026981219e4e361e2d844facc45fda4318",
    "number_computed_in_text": "5bd8f896579c1974a78ae4fd58a64d7bfaaecd51df3526e82686824142d8bd05",
}
# Decision of 29.11.2026: with a reading and a line of package B2, the block drops its "Answer type: count" line in
# both SQL turns; nothing else changed against 92a0fbe2..., the digest of monolithic D1.
SINGLE_FULL_BODY_DIGEST = "f8f3211d73008189feed54ab636c65587aab3c2babeabd776bf1f9a72fac3220"
REQUIRED_BODY_KEYS = {"model", "messages", "stream", "think", "format", "keep_alive", "options"}


def _sha256_json(payload: object) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _full_off_digest(tmp_path: Path, fake: FakeServer, name: str, **answering: object) -> str:
    before = len(fake.bodies("/api/chat"))
    seen_json = json.loads(pkg_b.seen(tmp_path, fake, name, **answering))
    bodies = fake.bodies("/api/chat")[before:]
    assert bodies and all(REQUIRED_BODY_KEYS <= set(b) for b in bodies)
    return _sha256_json({"bodies": bodies, "seen": seen_json})


@pytest.mark.parametrize("name", sorted(pkg_d1.BASE))
def test_guard_sql_understand_false_and_mode_off_match_base_full_body_digests(
    tmp_path: Path, fake: FakeServer, name: str,
) -> None:
    assert pkg_b.digest(tmp_path / "false_b", fake, name, sql_understand=False,
                         sql_share_denominator_fix=False) == pkg_d1.BASE[name]
    assert pkg_b.digest(
        tmp_path / "mode_off_b", fake, name, sql_understand=True, understand_mode="off",
        sql_share_denominator_fix=False,
    ) == pkg_d1.BASE[name]
    assert _full_off_digest(tmp_path / "false_full", fake, name, sql_understand=False,
                         sql_share_denominator_fix=False) == OFF_FULL_BODY_DIGESTS[name]
    assert _full_off_digest(
        tmp_path / "mode_off_full", fake, name, sql_understand=True, understand_mode="off",
        sql_share_denominator_fix=False,
    ) == OFF_FULL_BODY_DIGESTS[name]


def test_guard_single_mode_hashes_full_chat_body_and_ignores_subphase_prompt_edits(
    tmp_path: Path, fake: FakeServer,
) -> None:
    pred, line, bodies = call_tests._run(
        tmp_path / "single",
        fake,
        call_tests._sql(call_tests.READING),
        *call_tests.SQL_REPLIES,
        sql_understand=True,
        understand_mode="single",
        # Package E1 (29.11.2026) came later: off, so the digest of the base still holds.
        sql_empty_diagnose=False,
        sql_share_denominator_fix=False,
    )
    assert len(bodies) == 3 and all(REQUIRED_BODY_KEYS <= set(b) for b in bodies)
    payload = {
        "bodies": bodies,
        "pred": pred,
        "line": {key: line.get(key) for key in ("status", "calls", "tokens", "counters", "hashes")},
    }
    digest = _sha256_json(payload)
    assert digest == SINGLE_FULL_BODY_DIGEST

    # Changing any P3-P5 prompt file hash does not alter run_hash when sql_understand=false or understand_mode="single".
    hashes = dict(load_prompts().hashes)
    mutated = hashes | {name: "f" * 64 for name in UNDERSTAND_SUBPHASE_PROMPTS}
    cfg_off = tmp_path / "off.toml"
    cfg_off.write_text("[answering]\nsql_understand = false\n", encoding="utf-8")
    cfg_single = tmp_path / "single.toml"
    cfg_single.write_text('[answering]\nsql_understand = true\nunderstand_mode = "single"\n', encoding="utf-8")
    cfg_sub = tmp_path / "sub.toml"
    cfg_sub.write_text('[answering]\nsql_understand = true\nunderstand_mode = "subphases"\n', encoding="utf-8")

    s_off = load_run_settings(cfg_off)
    s_single = load_run_settings(cfg_single)
    s_sub = load_run_settings(cfg_sub)
    assert s_off.run_hash(hashes) == s_off.run_hash(mutated)
    assert s_single.run_hash(hashes) == s_single.run_hash(mutated)
    assert s_sub.run_hash(hashes) != s_sub.run_hash(mutated)
