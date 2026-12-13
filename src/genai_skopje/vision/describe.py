"""One description of one image by the run's own model (round 013, 23.11.2026).

A description is one chat call through budgeted_chat, so it is a call of the question's budget and a pair of lines of
the run log (stage "vision"), without thinking and with at most max_tokens_per_call tokens. One found in the
description cache is charged all the same (decision O1 of 23.11.2026): a call_start and a call_finish of stage
"vision_cached" with the tokens it generated when it was made, so the budget and check_run_log count it; only the time
is saved.

A description is skipped, never raised, with a short code for the answer line:
- vision_budget: no call left, or fewer than reserve_tokens generated tokens would be left after it; nothing is sent
  and nothing is logged.
- vision_too_large: more than max_image_bytes or max_image_pixels; vision_damaged: not an image Pillow decodes.
- vision_context: the prompt does not fit the context; vision_model_error: the server failed or answered in the wrong
  shape, after the retries budgeted_chat makes. The attempts stay counted as budgeted_chat counted them.
- vision_empty: the model described nothing; nothing is cached.
A description cut at its token cap (done_reason "length") is kept.
"""

import hashlib
import io
import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.config import ModelSettings
from genai_skopje.model.server import ChatReply, ModelServer, ServerError, image_message
from genai_skopje.readers.ocr import JPEG_MAGIC, PNG_MAGIC, package
from genai_skopje.vision.cache import Stored, description_key, load_description, store_description
from genai_skopje.vision.config import VisionSettings

STAGE = "vision"
CACHED_STAGE = "vision_cached"
BUDGET = "vision_budget"
TOO_LARGE = "vision_too_large"
DAMAGED = "vision_damaged"
CONTEXT = "vision_context"
MODEL_ERROR = "vision_model_error"
EMPTY = "vision_empty"
_DEFAULT_PIL_MAX_PIXELS = 89_478_485
# The skip of a call budgeted_chat did not finish.
_SKIPS = ((BudgetExceeded, BUDGET), (ContextOverflow, CONTEXT), (ServerError, MODEL_ERROR))


@dataclass(frozen=True)
class Described:
    # The description, or None when it was skipped for `skip`.
    text: str | None
    skip: str | None = None
    # Attempts sent to the server, as the budget counted them; descriptions charged from the cache.
    calls: int = 0
    cached: int = 0
    # The generated tokens the budget was charged.
    tokens: int = 0
    # "px_<orig_w>x<orig_h>_to_<nw>x<nh>" when proportionally downscaled; None otherwise.
    resized: str | None = None


class _TooLarge(Exception):
    pass


def _size(data: bytes, vision: VisionSettings) -> tuple[int, int]:
    """The width and height of an image that decodes whole; _TooLarge over max_image_pixels, checked before the
    pixels are decoded."""
    pil = package("PIL.Image", "Pillow")
    try:
        with pil.open(io.BytesIO(data)) as image:
            width, height = image.size
            if width * height > vision.max_image_pixels:
                raise _TooLarge
            image.load()
    except pil.DecompressionBombError:
        raise _TooLarge from None
    return width, height


def _affordable(budget: QuestionBudget, vision: VisionSettings) -> bool:
    return (budget.calls < budget.max_calls
            and budget.remaining_tokens - vision.max_tokens_per_call >= vision.reserve_tokens)


def _charge(server: ModelServer, budget: QuestionBudget, log: RunLog | None, stored: Stored, estimate: int,
            vision: VisionSettings) -> None:
    """A cached description, charged as a call of what it generated when it was made, with the cap of a fresh one."""
    num_predict = min(vision.max_tokens_per_call, budget.remaining_tokens)
    estimated = math.ceil(estimate * server.settings.estimate_scale)
    budget.start_call()
    try:
        if log is not None:
            log.call_start(budget.question_id, num_predict, estimated, stage=CACHED_STAGE)
    finally:
        budget.finish_call(stored.generated)
        if log is not None:
            log.call_finish(budget.question_id, status="ok", generated=stored.generated,
                            reply=ChatReply(stored.text, stored.generated, None, stored.done_reason, 0.0),
                            estimate=estimated, stage=CACHED_STAGE)


def _max_image_tokens(model: ModelSettings, budget: QuestionBudget, vision: VisionSettings) -> int:
    num_predict = min(vision.max_tokens_per_call, max(budget.remaining_tokens, 1))
    room = model.num_ctx - num_predict - model.context_margin_tokens
    max_raw = max(0, int(room / model.estimate_scale) + 2)
    while max_raw > 0 and math.ceil(max_raw * model.estimate_scale) > room:
        max_raw -= 1
    return max_raw - len(vision.prompt)


def _fits_quotas(w: int, h: int, vision: VisionSettings, max_img_tokens: int) -> bool:
    p = vision.image_token_pixels
    return w * h <= vision.max_image_pixels and math.ceil(w / p) * math.ceil(h / p) <= max_img_tokens


def _target_dimensions(orig_w: int, orig_h: int, vision: VisionSettings, max_img_tokens: int) -> tuple[int, int]:
    if _fits_quotas(orig_w, orig_h, vision, max_img_tokens):
        return orig_w, orig_h
    s_hi = min(1.0, math.sqrt(vision.max_image_pixels / (orig_w * orig_h)))
    cand_px = (max(1, math.floor(orig_w * s_hi)), max(1, math.floor(orig_h * s_hi)))
    if _fits_quotas(cand_px[0], cand_px[1], vision, max_img_tokens):
        return cand_px
    lo, hi = 0.0, s_hi
    for _ in range(52):
        mid = (lo + hi) * 0.5
        mw, mh = max(1, math.floor(orig_w * mid)), max(1, math.floor(orig_h * mid))
        if _fits_quotas(mw, mh, vision, max_img_tokens):
            lo = mid
        else:
            hi = mid
    return max(1, math.floor(orig_w * lo)), max(1, math.floor(orig_h * lo))


def _encode_resized(image: object, nw: int, nh: int, fmt: str, vision: VisionSettings, pil: object) -> tuple[bytes, int, int]:
    cur_w, cur_h = nw, nh
    while True:
        work = image if image.size == (cur_w, cur_h) else image.resize((cur_w, cur_h), pil.Resampling.LANCZOS)  # type: ignore[attr-defined]
        buf = io.BytesIO()
        if fmt == "JPEG":
            rgb = work if work.mode == "RGB" else work.convert("RGB")
            rgb.save(buf, format="JPEG", quality=85)
        else:
            out_im = work if work.mode in ("RGB", "RGBA", "L") else work.convert("RGB")
            out_im.save(buf, format="PNG")
        encoded = buf.getvalue()
        if len(encoded) <= vision.max_image_bytes:
            return encoded, cur_w, cur_h
        cur_w = math.floor(cur_w * 0.8)
        cur_h = math.floor(cur_h * 0.8)
        if min(cur_w, cur_h) < vision.min_image_side:
            raise _TooLarge


def _open_header(data: bytes, pil: object) -> object:
    """The image of `data`, opened to its header. A JPEG or a PNG opens by its own Pillow plugin, which skips
    Pillow's decompression bomb check, so its global MAX_IMAGE_PIXELS is never changed; the pixel limits of the vision
    settings apply instead, and a global limit set below Pillow's default still holds (round 019b, 25.11.2026). Any
    other format opens with Pillow's own check."""
    if data.startswith(JPEG_MAGIC):
        image = package("PIL.JpegImagePlugin", "Pillow").JpegImageFile(io.BytesIO(data))
    elif data.startswith(PNG_MAGIC):
        image = package("PIL.PngImagePlugin", "Pillow").PngImageFile(io.BytesIO(data))
    else:
        return pil.open(io.BytesIO(data))  # type: ignore[attr-defined]
    lowered = pil.MAX_IMAGE_PIXELS  # type: ignore[attr-defined]
    if lowered is not None and lowered < _DEFAULT_PIL_MAX_PIXELS and image.size[0] * image.size[1] > 2 * lowered:
        image.close()
        raise _TooLarge
    return image


def _prepare_downscaled(
    data: bytes, server: ModelServer, budget: QuestionBudget, vision: VisionSettings,
    natural_size: tuple[int, int] | None,
) -> tuple[bytes | None, int, int, str | None, str | None]:
    pil = package("PIL.Image", "Pillow")
    max_img_tokens = _max_image_tokens(server.settings, budget, vision)
    budget_ok = _affordable(budget, vision) and budget.remaining_tokens >= server.settings.min_call_tokens
    sent_data: bytes | None = None
    orig_w = orig_h = final_w = final_h = 0
    skip_code: str | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with _open_header(data, pil) as image:
                orig_w, orig_h = image.size
                fmt = (image.format or "PNG").upper()
                if fmt != "JPEG" and orig_w * orig_h > vision.max_full_decode_pixels:
                    raise _TooLarge
                nw, nh = (
                    _target_dimensions(orig_w, orig_h, vision, max_img_tokens)
                    if max_img_tokens >= 1 else (orig_w, orig_h)
                )
                needs_change = (nw, nh) != (orig_w, orig_h) or len(data) > vision.max_image_bytes
                if fmt == "JPEG" and needs_change:
                    image.draft("RGB", (nw, nh))
                if image.size[0] * image.size[1] > vision.max_decode_pixels:
                    raise _TooLarge
                image.load()
                was_downscaled = (
                    (nw < natural_size[0] - 1 or nh < natural_size[1] - 1 or (nw, nh) != (orig_w, orig_h))
                    if natural_size is not None else ((nw, nh) != (orig_w, orig_h))
                )
                min_side_tokens = math.ceil(vision.min_image_side / vision.image_token_pixels) ** 2
                ctx_squeezed = max_img_tokens < 1 or (was_downscaled and max_img_tokens < min_side_tokens)
                if not budget_ok:
                    skip_code = BUDGET
                elif ctx_squeezed:
                    skip_code = CONTEXT
                elif was_downscaled and min(nw, nh) < vision.min_image_side:
                    raise _TooLarge
                elif not needs_change:
                    sent_data, final_w, final_h = data, orig_w, orig_h
                else:
                    sent_data, final_w, final_h = _encode_resized(image, nw, nh, fmt, vision, pil)
    except (_TooLarge, pil.DecompressionBombError, MemoryError):
        skip_code = TOO_LARGE

    if skip_code is not None:
        return None, 0, 0, None, skip_code
    if natural_size is not None:
        nat_w, nat_h = natural_size
        was_shrunk = final_w < nat_w - 1 or final_h < nat_h - 1
        tag = f"px_{nat_w}x{nat_h}_to_{final_w}x{final_h}" if was_shrunk else None
    else:
        tag = f"px_{orig_w}x{orig_h}_to_{final_w}x{final_h}" if (final_w, final_h) != (orig_w, orig_h) else None
    return sent_data, final_w, final_h, tag, None


def describe_image(data: bytes, *, server: ModelServer, budget: QuestionBudget, log: RunLog | None,
                   vision: VisionSettings, cache_dir: Path | None,
                   sleep: Callable[[float], None] = time.sleep,
                   natural_size: tuple[int, int] | None = None) -> Described:
    """The description of the image `data` (JPEG or PNG bytes), or why it was skipped."""
    if not vision.downscale_to_quota:
        if len(data) > vision.max_image_bytes:
            return Described(None, TOO_LARGE)
        try:
            width, height = _size(data, vision)
        except _TooLarge:
            return Described(None, TOO_LARGE)
        except Exception:
            return Described(None, DAMAGED)
        if not _affordable(budget, vision):
            return Described(None, BUDGET)
        sent_data, resized_tag = data, None
    else:
        try:
            sent_data, width, height, resized_tag, skip_code = _prepare_downscaled(
                data, server, budget, vision, natural_size,
            )
        except Exception:
            return Described(None, DAMAGED)
        if skip_code is not None:
            return Described(None, skip_code)
        assert sent_data is not None

    # Every character of the prompt counts as a token, an upper bound without a tokenizer, and the image by its tiles.
    pixels = vision.image_token_pixels
    estimate = len(vision.prompt) + math.ceil(width / pixels) * math.ceil(height / pixels)
    image_sha256 = hashlib.sha256(sent_data).hexdigest()
    key = description_key(vision, server.settings)
    calls, tokens = budget.calls, budget.tokens
    stored = load_description(cache_dir, image_sha256, key, vision.max_tokens_per_call)
    if stored is not None:
        _charge(server, budget, log, stored, estimate, vision)
        return Described(stored.text, None, 0, 1, budget.tokens - tokens, resized_tag)
    try:
        reply = budgeted_chat(server, budget, [image_message(vision.prompt, [sent_data])], None,
                              lambda messages: estimate, log=log, sleep=sleep, cap=vision.max_tokens_per_call,
                              think=False, stage=STAGE)
    except (BudgetExceeded, ContextOverflow, ServerError) as error:
        code = BUDGET if isinstance(error, BudgetExceeded) else CONTEXT if isinstance(error, ContextOverflow) \
            else MODEL_ERROR
        return Described(None, code, budget.calls - calls, 0, budget.tokens - tokens)
    text = reply.content.strip()
    if not text:
        return Described(None, EMPTY, budget.calls - calls, 0, budget.tokens - tokens)
    generated = vision.max_tokens_per_call if reply.eval_count is None else reply.eval_count
    store_description(cache_dir, image_sha256, key, Stored(text, generated, reply.done_reason))
    return Described(text, None, budget.calls - calls, 0, budget.tokens - tokens, resized_tag)
