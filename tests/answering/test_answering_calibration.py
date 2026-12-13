"""The calibration of the prompt estimate (package D2 plan, step 3.2, 16.11.2026): the first call of each question,
the ratio of the server's count to the estimate by nearest rank, and the suggested scale."""

import json

from genai_skopje.answering.calibration import calibrate


def log(*entries: dict) -> str:
    return "".join(json.dumps(entry) + "\n" for entry in entries)


def finish(qid: str, estimate: int, prompt: object) -> dict:
    return {"type": "call_finish", "id": qid, "status": "ok", "generated": 5, "prompt_eval_count": prompt,
            "estimate": estimate}


def test_the_percentiles_are_taken_by_nearest_rank() -> None:
    # 101 ratios 0.01 .. 1.01: p50 is the 51st, p95 the 96th.
    found = calibrate(log(*(finish(f"q{i}", 100, i) for i in range(1, 102))), 1.0)

    assert (found.count, found.p50, found.p95, found.suggested_scale) == (101, 0.51, 0.96, 0.96)


def test_an_estimate_of_one_token_counts_and_none_of_zero() -> None:
    found = calibrate(log(finish("a", 1, 2), finish("b", 0, 3)), 1.0)

    assert (found.count, found.p50, found.suggested_scale) == (1, 2.0, 2.0)


def test_a_count_that_is_no_whole_number_is_passed_over() -> None:
    assert calibrate(log(finish("a", 100, True), finish("b", 100, "90"), finish("c", 100.0, 90)), 1.0) is None
