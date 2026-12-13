"""One description of one image: a call of the question's budget through budgeted_chat, a description from the cache
charged all the same (decision O1 of 23.11.2026), and every reason a description is skipped instead of raising
(round 013, 23.11.2026)."""

import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import pytest

from genai_skopje.budget import QuestionBudget, RunLog, check_run_log
from genai_skopje.vision.cache import Stored, description_key, load_description, store_description
from genai_skopje.vision.describe import Described, describe_image
from model.fakeserver import FakeServer, Reply, chat_body, fake  # noqa: F401 - fake is a fixture
from visionfixtures import DESCRIPTION, VISION, jpeg, model_server, png, vision

IMAGE = png()
IMAGE_SHA256 = hashlib.sha256(IMAGE).hexdigest()


def run_log(tmp_path: Path) -> RunLog:
    log = RunLog(tmp_path / "run.jsonl")
    log.run(model_digest="d" * 64, runtime_version="0.9.1", settings_hash="h", prompt_hashes={}, commit="c",
            gpu="g", platform="p")
    return log


def lines(log: RunLog) -> list[dict]:
    return [entry for entry in log.entries() if entry["type"] != "run"]


def describe(fake: FakeServer, data: bytes = IMAGE, budget: QuestionBudget | None = None, log: RunLog | None = None,
             cache: Path | None = None, settings=VISION, **model: object) -> Described:
    return describe_image(data, server=model_server(fake, **model), budget=budget or QuestionBudget("q1"), log=log,
                          vision=settings, cache_dir=cache, sleep=lambda seconds: None)


def test_a_fresh_description_is_one_call_of_the_budget_with_the_image(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=41)))
    budget, log = QuestionBudget("q1"), run_log(tmp_path)

    described = describe(fake, budget=budget, log=log, cache=tmp_path / "cache")

    assert described == Described(DESCRIPTION, None, calls=1, cached=0, tokens=41)
    assert (budget.calls, budget.tokens) == (1, 41)
    body = fake.bodies("/api/chat")[0]
    assert body["messages"] == [{"role": "user", "content": VISION.prompt,
                                 "images": [base64.b64encode(IMAGE).decode("ascii")]}]
    assert body["think"] is False and body["options"]["num_predict"] == 512 and "format" not in body
    # The prompt counts each character as a token and the image ceil(64/32) * ceil(32/32) of them.
    estimate = len(VISION.prompt) + 2
    assert lines(log) == [
        {"type": "call_start", "id": "q1", "num_predict": 512, "estimate": estimate, "stage": "vision"},
        {"type": "call_finish", "id": "q1", "status": "ok", "generated": 41, "done_reason": "stop", "eval_count": 41,
         "prompt_eval_count": 100, "seconds": lines(log)[1]["seconds"], "estimate": estimate, "stage": "vision"}]


def test_a_fresh_description_is_stored_in_the_cache(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(f"  {DESCRIPTION}\n", eval_count=41)))
    server = model_server(fake)

    describe(fake, cache=tmp_path)

    key = description_key(VISION, server.settings)
    assert load_description(tmp_path, IMAGE_SHA256, key, 512) == Stored(DESCRIPTION, 41, "stop")


def test_the_image_estimate_rounds_each_side_up(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    log = run_log(tmp_path)

    describe(fake, png(65, 33), log=log)

    assert lines(log)[0]["estimate"] == len(VISION.prompt) + math.ceil(65 / 32) * math.ceil(33 / 32)


def test_a_reply_without_a_count_is_charged_its_whole_cap(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=None)))
    budget = QuestionBudget("q1")

    described = describe(fake, budget=budget, cache=tmp_path)

    assert (described.tokens, budget.tokens) == (512, 512)
    assert load_description(tmp_path, IMAGE_SHA256, description_key(
        VISION, model_server(fake).settings), 512).generated == 512


def test_a_reply_cut_at_the_cap_is_kept(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body("A map with two green", eval_count=512, done_reason="length")))

    described = describe(fake, cache=tmp_path)

    assert (described.text, described.skip) == ("A map with two green", None)
    assert load_description(tmp_path, IMAGE_SHA256, description_key(
        VISION, model_server(fake).settings), 512) == Stored("A map with two green", 512, "length")


def test_a_cached_description_is_charged_without_a_call(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=41)))
    first_log = run_log(tmp_path / "first")
    describe(fake, log=first_log, cache=tmp_path / "cache")
    budget, log = QuestionBudget("q2"), run_log(tmp_path / "second")

    described = describe(fake, budget=budget, log=log, cache=tmp_path / "cache")

    assert described == Described(DESCRIPTION, None, calls=0, cached=1, tokens=41)
    assert len(fake.bodies("/api/chat")) == 1
    assert (budget.calls, budget.tokens) == (1, 41)
    estimate = len(VISION.prompt) + 2
    assert lines(log) == [
        {"type": "call_start", "id": "q2", "num_predict": 512, "estimate": estimate, "stage": "vision_cached"},
        {"type": "call_finish", "id": "q2", "status": "ok", "generated": 41, "done_reason": "stop", "eval_count": 41,
         "prompt_eval_count": None, "seconds": 0.0, "estimate": estimate, "stage": "vision_cached"}]
    log.answer(budget, status="ok", counters={})
    assert check_run_log(log.path) == []
    assert check_run_log(log.path, max_calls=0) == ["q2: 1 calls, over 0."]


def test_a_cached_description_without_a_log_is_still_charged(fake: FakeServer, tmp_path: Path) -> None:
    store_description(tmp_path, IMAGE_SHA256,
                      description_key(VISION, model_server(fake).settings), Stored(DESCRIPTION, 30, "length"))
    budget = QuestionBudget("q1")

    described = describe(fake, budget=budget, cache=tmp_path)

    assert (described.text, described.cached, budget.calls, budget.tokens) == (DESCRIPTION, 1, 1, 30)
    assert fake.bodies("/api/chat") == []


@pytest.mark.parametrize("calls, tokens, reserve, code", [
    (0, 12000 - 512 - 8000, 8000, None), (0, 12000 - 512 - 8000 + 1, 8000, "vision_budget"),
    (14, 0, 8000, None), (15, 0, 8000, "vision_budget"),
], ids=["tokens-exactly-on-the-reserve", "one-token-under", "one-call-left", "no-call-left"])
def test_a_description_goes_only_when_the_budget_keeps_its_reserve(fake: FakeServer, tmp_path: Path, calls: int,
                                                                   tokens: int, reserve: int,
                                                                   code: str | None) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=1)))
    budget, log = QuestionBudget.resumed("q1", calls, tokens), run_log(tmp_path)

    described = describe(fake, budget=budget, log=log, settings=vision(reserve_tokens=reserve))

    assert described.skip == code
    if code is not None:
        assert (described.text, described.calls, described.tokens) == (None, 0, 0)
        assert fake.bodies("/api/chat") == [] and lines(log) == [] and (budget.calls, budget.tokens) == (calls, tokens)


def test_a_cached_description_needs_the_budget_too(fake: FakeServer, tmp_path: Path) -> None:
    store_description(tmp_path, IMAGE_SHA256,
                      description_key(VISION, model_server(fake).settings), Stored(DESCRIPTION, 30, "stop"))
    budget = QuestionBudget.resumed("q1", 15, 0)

    assert describe(fake, budget=budget, cache=tmp_path).skip == "vision_budget"
    assert budget.calls == 15


def test_a_budget_under_min_call_tokens_is_a_budget_skip(fake: FakeServer, tmp_path: Path) -> None:
    budget, log = QuestionBudget.resumed("q1", 0, 11950), run_log(tmp_path)

    described = describe(fake, budget=budget, log=log, settings=vision(reserve_tokens=0, max_tokens_per_call=1))

    assert (described.skip, described.calls) == ("vision_budget", 0)
    assert fake.bodies("/api/chat") == [] and lines(log) == []


@pytest.mark.parametrize("changes, code", [
    ({"max_image_bytes": len(IMAGE)}, None),
    ({"max_image_bytes": 10}, "vision_too_large"),
    ({"max_image_pixels": 64 * 32}, None),
    ({"max_image_pixels": 400, "min_image_side": 16}, "vision_too_large"),
], ids=["bytes-on", "bytes-below-min-side", "pixels-on", "pixels-below-min-side"])
def test_an_image_over_a_limit_is_not_described(fake: FakeServer, tmp_path: Path, changes: dict,
                                                code: str | None) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    log = run_log(tmp_path)

    described = describe(fake, log=log, settings=vision(**changes))

    assert described.skip == code
    assert len(fake.bodies("/api/chat")) == (code is None)
    assert len(lines(log)) == (0 if code else 2)


def test_more_pixels_than_pillow_opens_safely_is_too_large(fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)

    assert describe(fake, png(64, 32)).skip == "vision_too_large"
    assert fake.bodies("/api/chat") == []


@pytest.mark.parametrize("data", [b"\x89PNG\r\n\x1a\n" + b"\x00" * 40, IMAGE[:len(IMAGE) // 2], b"", b"not an image"],
                         ids=["header-only", "truncated", "empty", "text"])
def test_an_image_that_does_not_decode_is_damaged(fake: FakeServer, tmp_path: Path, data: bytes) -> None:
    log = run_log(tmp_path)

    described = describe(fake, data, log=log)

    assert (described.text, described.skip, described.calls) == (None, "vision_damaged", 0)
    assert fake.bodies("/api/chat") == [] and lines(log) == []


def test_without_pillow_an_image_is_damaged(fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    assert describe(fake).skip == "vision_damaged"


def test_a_jpeg_is_described_as_its_own_bytes(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION)))
    data = jpeg()

    assert describe(fake, data).text == DESCRIPTION
    assert fake.bodies("/api/chat")[0]["messages"][0]["images"] == [base64.b64encode(data).decode("ascii")]


def test_a_prompt_that_does_not_fit_the_context_is_not_sent(fake: FakeServer, tmp_path: Path) -> None:
    log = run_log(tmp_path)

    described = describe(fake, log=log, settings=vision(image_token_pixels=1), num_ctx=1500, estimate_scale=2.5)

    assert (described.skip, described.calls) == ("vision_context", 0)
    assert fake.bodies("/api/chat") == [] and lines(log) == []


def test_a_prompt_the_server_counts_over_the_context_is_a_counted_context_skip(fake: FakeServer,
                                                                              tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=20, prompt_eval_count=16384)))
    budget, log = QuestionBudget("q1"), run_log(tmp_path)

    described = describe(fake, budget=budget, log=log, cache=tmp_path / "cache")

    assert (described.text, described.skip, described.calls, described.tokens) == (None, "vision_context", 1, 20)
    assert [line["status"] for line in lines(log) if line["type"] == "call_finish"] == ["context_overflow"]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("replies, calls, status", [
    ([Reply({"error": "bad image"}, 400)], 1, ["request_error"]),
    ([Reply({"error": "down"}, 503)], 2, ["unavailable", "unavailable"]),
    ([Reply({"done": True})], 1, ["protocol_error"]),
    ([Reply(chat_body(DESCRIPTION, eval_count=600))], 1, ["overrun"]),
], ids=["refused", "unavailable-after-the-retry", "wrong-shape", "overrun"])
def test_a_model_failure_is_a_model_error_skip_with_its_attempts_counted(fake: FakeServer, tmp_path: Path,
                                                                         replies: list, calls: int,
                                                                         status: list) -> None:
    fake.on("/api/chat", *replies)
    budget, log = QuestionBudget("q1"), run_log(tmp_path)

    described = describe(fake, budget=budget, log=log, cache=tmp_path / "cache")

    assert (described.text, described.skip, described.calls) == (None, "vision_model_error", calls)
    assert budget.calls == calls and described.tokens == budget.tokens
    assert [line["status"] for line in lines(log) if line["type"] == "call_finish"] == status
    assert not (tmp_path / "cache").exists()


def test_a_transport_failure_then_a_reply_counts_both_attempts(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply({"error": "down"}, 503), Reply(chat_body(DESCRIPTION, eval_count=9)))
    budget = QuestionBudget("q1")

    described = describe(fake, budget=budget)

    assert (described.text, described.calls, described.tokens) == (DESCRIPTION, 2, 512 + 9)
    assert (budget.calls, budget.tokens) == (2, 512 + 9)


@pytest.mark.parametrize("content", ["", "  \n "], ids=["empty", "blank"])
def test_an_empty_reply_is_an_empty_skip_and_is_not_cached(fake: FakeServer, tmp_path: Path, content: str) -> None:
    fake.on("/api/chat", Reply(chat_body(content, eval_count=3)))
    budget = QuestionBudget("q1")

    described = describe(fake, budget=budget, cache=tmp_path / "cache")

    assert described == Described(None, "vision_empty", calls=1, cached=0, tokens=3)
    assert not (tmp_path / "cache").exists()


def test_the_cache_is_used_only_with_the_same_key(fake: FakeServer, tmp_path: Path) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=5)))
    describe(fake, cache=tmp_path)

    again = describe(fake, cache=tmp_path, settings=vision(max_tokens_per_call=256))

    assert (again.calls, again.cached) == (1, 0)
    assert len(fake.bodies("/api/chat")) == 2
    assert json.loads(next((tmp_path / "vision").rglob("*.json")).read_text(encoding="utf-8"))["text"] == DESCRIPTION


def test_image_at_quota_is_untouched_and_one_pixel_over_is_downscaled_proportionally(
        fake: FakeServer, tmp_path: Path) -> None:
    import io
    from PIL import Image

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=12)))
    exact = png(200, 100)
    cfg = vision(max_image_pixels=20_000, max_image_bytes=len(exact))
    d_exact = describe(fake, exact, settings=cfg)
    assert d_exact == Described(DESCRIPTION, None, calls=1, cached=0, tokens=12)
    assert d_exact.resized is None
    assert fake.bodies("/api/chat")[0]["messages"][0]["images"] == [base64.b64encode(exact).decode("ascii")]

    over_px = png(201, 100)
    d_over = describe(fake, over_px, settings=vision(max_image_pixels=20_000), cache=tmp_path / "cache")
    assert d_over.text == DESCRIPTION and d_over.skip is None
    assert d_over.resized is not None and d_over.resized.startswith("px_201x100_to_")
    sent_over = base64.b64decode(fake.bodies("/api/chat")[1]["messages"][0]["images"][0])
    with Image.open(io.BytesIO(sent_over)) as im:
        nw, nh = im.size
    assert nw * nh <= 20_000 and nw < 201
    assert abs((nw / nh) - (201 / 100)) < 0.05

    # Cached hit on the downscaled image charges from cache without a second network call.
    d_cached = describe(fake, over_px, settings=vision(max_image_pixels=20_000), cache=tmp_path / "cache")
    assert (d_cached.calls, d_cached.cached, d_cached.resized) == (0, 1, d_over.resized)

    # JPEG and RGBA PNG byte-limit shrinking.
    big_jpg = jpeg(400, 300)
    d_jpg = describe(fake, big_jpg, settings=vision(max_image_pixels=30_000))
    assert d_jpg.text == DESCRIPTION and d_jpg.resized == "px_400x300_to_200x150"

    import random

    noisy_buf = io.BytesIO()
    noisy_im = Image.frombytes("RGBA", (160, 120), random.Random(42).randbytes(160 * 120 * 4))
    noisy_im.save(noisy_buf, "PNG")
    noisy_png = noisy_buf.getvalue()
    tight_bytes = int(len(noisy_png) * 0.65)
    d_bytes = describe(fake, noisy_png, settings=vision(max_image_bytes=tight_bytes))
    assert d_bytes.text == DESCRIPTION and d_bytes.skip is None
    sent_b = base64.b64decode(fake.bodies("/api/chat")[-1]["messages"][0]["images"][0])
    assert len(sent_b) <= tight_bytes


def test_context_token_quota_scales_image_for_any_num_ctx_without_hardcoded_16384(
        fake: FakeServer, tmp_path: Path) -> None:
    import io
    from PIL import Image

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=10)))
    large = png(1024, 768)
    log_small = run_log(tmp_path / "small")
    d_small = describe(
        fake, large, log=log_small,
        settings=vision(max_image_pixels=10_000_000, image_token_pixels=32),
        num_ctx=1600, estimate_scale=1.15,
    )
    assert d_small.text == DESCRIPTION and d_small.skip is None and d_small.resized is not None
    sent_small = base64.b64decode(fake.bodies("/api/chat")[0]["messages"][0]["images"][0])
    with Image.open(io.BytesIO(sent_small)) as im:
        sw, sh = im.size
    room_small = 1600 - 512 - 256
    raw_est = len(VISION.prompt) + math.ceil(sw / 32) * math.ceil(sh / 32)
    assert math.ceil(raw_est * 1.15) <= room_small

    # With num_ctx=32768 (above 16384!), an image needing ~18,000 image tokens fits untouched without downscaling!
    wide = png(1200, 960)  # At image_token_pixels=8 -> 150 * 120 = 18,000 tokens (> 16384, < 32768).
    d_32k = describe(
        fake, wide,
        settings=vision(max_image_pixels=5_000_000, image_token_pixels=8),
        num_ctx=32768,
    )
    assert d_32k.text == DESCRIPTION and d_32k.skip is None and d_32k.resized is None
    assert fake.bodies("/api/chat")[1]["messages"][0]["images"] == [base64.b64encode(wide).decode("ascii")]


def test_tiny_damaged_huge_parametrized_and_memory_or_bomb_images(
        fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    import warnings
    from PIL import Image

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=8)))

    # 1. Naturally tiny images (< min_image_side=16) are NOT downscaled and NOT rejected.
    for tw, th in ((1, 1), (4, 4), (15, 9)):
        tiny_bytes = png(tw, th)
        res = describe(fake, tiny_bytes)
        assert res.text == DESCRIPTION and res.resized is None

    # 2. Extreme aspect ratio where proportional downscaling drops a side below min_image_side -> vision_too_large.
    banner = png(2000, 20)
    assert describe(fake, banner, settings=vision(max_image_pixels=2_000, min_image_side=16)).skip == "vision_too_large"

    # 3. Huge JPEG (5000x4000 = 20 MP) with max_decode_pixels=2,000,000 succeeds via draft() before load(), with 0 warnings!
    huge_jpg = jpeg(5000, 4000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d_hjpg = describe(
            fake, huge_jpg,
            settings=vision(max_image_pixels=500_000, max_decode_pixels=2_000_000),
        )
    assert d_hjpg.text == DESCRIPTION and d_hjpg.skip is None and d_hjpg.resized is not None
    assert caught == []

    # 4. Non-JPEG (PNG 1500x1000 = 1.5 MP) exceeding max_decode_pixels=1,000,000 is refused before load() as vision_too_large!
    big_png = png(1500, 1000)
    assert describe(fake, big_png, settings=vision(max_decode_pixels=1_000_000)).skip == "vision_too_large"

    # 5. MemoryError during resize and extreme context overflow (max_img_tokens < 1).
    assert describe(fake, png(64, 32), num_ctx=1500, estimate_scale=5.0).skip == "vision_context"

    def oom_resize(self, *args, **kwargs):
        raise MemoryError("simulated out of memory")

    with monkeypatch.context() as mp:
        mp.setattr(Image.Image, "resize", oom_resize)
        assert describe(fake, png(200, 200), settings=vision(max_image_pixels=10_000)).skip == "vision_too_large"


def test_guard_downscale_off_skips_oversized_images_with_vision_too_large(
        fake: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from PIL import Image

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=6)))
    for changes, expected_skip in (
        ({"downscale_to_quota": False, "max_image_bytes": len(IMAGE)}, None),
        ({"downscale_to_quota": False, "max_image_bytes": len(IMAGE) - 1}, "vision_too_large"),
        ({"downscale_to_quota": False, "max_image_pixels": 64 * 32}, None),
        ({"downscale_to_quota": False, "max_image_pixels": 64 * 32 - 1}, "vision_too_large"),
    ):
        res = describe(fake, IMAGE, settings=vision(**changes))
        assert res.skip == expected_skip
        assert res.resized is None

    off_cfg = vision(downscale_to_quota=False)
    assert describe(fake, b"corrupt", settings=off_cfg).skip == "vision_damaged"
    assert describe(fake, IMAGE, budget=QuestionBudget.resumed("q1", 15, 0), settings=off_cfg).skip == "vision_budget"

    with monkeypatch.context() as mp:
        mp.setattr(Image, "MAX_IMAGE_PIXELS", 100)
        assert describe(fake, IMAGE, settings=off_cfg).skip == "vision_too_large"


def test_aspect_banner_squeezed_below_min_side_when_context_fits_min_square_is_too_large(fake: FakeServer) -> None:
    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=6)))
    banner = png(3000, 20)
    res = describe(
        fake, banner,
        settings=vision(image_token_pixels=8, min_image_side=16),
        num_ctx=1600,
    )
    assert (res.skip, res.calls) == ("vision_too_large", 0)


@pytest.mark.parametrize("width, height", [(5000, 4000), (10000, 10000), (14000, 14000)])
def test_parametrized_huge_jpegs_above_pillow_bomb_thresholds_downscale_quietly(
        fake: FakeServer, width: int, height: int) -> None:
    import warnings

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=8)))
    huge_jpg = jpeg(width, height)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = describe(
            fake, huge_jpg,
            settings=vision(max_image_pixels=500_000, max_decode_pixels=4_000_000),
        )
    assert res.text == DESCRIPTION and res.skip is None
    assert res.resized is not None and res.resized.startswith(f"px_{width}x{height}_to_")
    assert caught == []


def test_a_png_over_the_full_decode_pixel_limit_is_too_large_without_decoding(
        fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    import io

    from PIL import Image, ImageFile

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=8)))
    loads: list[tuple[int, int]] = []
    real_load = ImageFile.ImageFile.load

    def counting(self):
        loads.append(self.size)
        return real_load(self)

    monkeypatch.setattr(ImageFile.ImageFile, "load", counting)
    # Over the default of 40,000,000 pixels: a PNG has no draft, so it would decode whole (round 019b).
    buffer = io.BytesIO()
    Image.new("L", (8000, 5001)).save(buffer, "PNG")
    assert describe(fake, buffer.getvalue()).skip == "vision_too_large"
    assert loads == [] and fake.bodies("/api/chat") == []
    assert VISION.max_full_decode_pixels == 40_000_000

    # Exactly at a lowered limit the PNG is described, one pixel over it is not.
    small = png(64, 32)
    assert describe(fake, small, settings=vision(max_full_decode_pixels=64 * 32 - 1)).skip == "vision_too_large"
    assert loads == []
    assert describe(fake, small, settings=vision(max_full_decode_pixels=64 * 32)).text == DESCRIPTION
    assert loads == [(64, 32)]


def test_decoding_never_changes_pillow_max_image_pixels(fake: FakeServer, monkeypatch: pytest.MonkeyPatch) -> None:
    import warnings

    from PIL import Image, ImageFile

    fake.on("/api/chat", Reply(chat_body(DESCRIPTION, eval_count=8)))
    before = Image.MAX_IMAGE_PIXELS
    seen: list[int | None] = []
    real_load = ImageFile.ImageFile.load

    def watching(self):
        seen.append(Image.MAX_IMAGE_PIXELS)
        return real_load(self)

    monkeypatch.setattr(ImageFile.ImageFile, "load", watching)
    # A JPEG still opens over Pillow's bomb limit and is drafted before it decodes, quietly, as before.
    huge = jpeg(14000, 14000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        drafted = describe(fake, huge, settings=vision(max_image_pixels=500_000, max_decode_pixels=4_000_000))
    assert drafted.text == DESCRIPTION and drafted.resized.startswith("px_14000x14000_to_")
    assert caught == []
    assert describe(fake, png(640, 480), settings=vision(max_image_pixels=10_000)).text == DESCRIPTION
    assert len(seen) >= 2 and set(seen) == {before}
    assert Image.MAX_IMAGE_PIXELS == before
