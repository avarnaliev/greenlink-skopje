# Model Specification (`MODELI.md`)

This document specifies the exact model, weight file checksums, `Modelfile`, Ollama version, and every model or sampling setting that affects output, together with the exact code locations where each setting is read and enforced.

Nothing in this repository downloads model weights automatically; all weights are loaded locally from the loopback Ollama server (`http://127.0.0.1:11434`).

---

## 1. Generative Model

| Property | Value |
|---|---|
| Ollama tag | `qwen35-lora015:q8_0` |
| Pinned Ollama manifest digest | `af8ccad2a0310ca414941b889ed26ead964521353ce367b687cac1deeff803a0` |
| Architecture / family | `qwen35` (`Qwen3_5ForConditionalGeneration`) |
| Base model | `Qwen/Qwen3.5-2B` (`https://huggingface.co/Qwen/Qwen3.5-2B`, Apache-2.0) |
| Language parameter count (`general.parameter_count`) | `1,881,825,088` (~1.88B in `model.gguf`; ~2.23B total HF parameters including the unmodified vision encoder in `mmproj-f16.gguf`) |
| Competition parameter cap | `3,000,000,000` (`[model] max_parameters`, cannot be raised) |
| Quantization | `Q8_0` (`model.gguf`), `F16` (`mmproj-f16.gguf`) |
| Combined Ollama model size | `2,680,239,548` bytes (~2.50 GiB) |
| Reported Ollama capabilities | `completion`, `vision`, `tools`, `thinking` |

### Provenance and Where to Obtain Weights

- **Base model:** `Qwen/Qwen3.5-2B` from Hugging Face (`https://huggingface.co/Qwen/Qwen3.5-2B`, Apache-2.0).
- **Fine-tuned language weights (`model.gguf`):** Text-only LoRA fine-tune merged into `Qwen/Qwen3.5-2B` (trained on synthetic SQL-agent trajectories generated strictly from Train-permitted datasets listed in `AllowedDatasets.csv`; vision encoder tensors kept unmodified), exported to `Q8_0` GGUF (`convert_hf_to_gguf.py --outtype q8_0`) using `llama.cpp` tag `b12177` (commit `6c01da6278ab6c69ed67d9124806b50d2b299ba7`, `https://github.com/ggml-org/llama.cpp`).
- **Vision projector (`mmproj-f16.gguf`):** Exported in `F16` directly from the unmodified `Qwen/Qwen3.5-2B` checkpoint using `llama.cpp` tag `b12177`.
- **Availability:** `qwen35-lora015:q8_0` is not hosted on the public Ollama library. To reproduce inference directly, obtain the three local files below (`model.gguf`, `mmproj-f16.gguf`, `Modelfile`) from the submission model package, verify their SHA256 checksums, and register the model locally with `ollama create`. The fine-tuning scripts and synthetic training dataset are provided separately from this inference package.

---

## 2. Weight Files and SHA256 Checksums

Every file must match its exact byte length and SHA256 digest (lowercase hex):

| File | Size (bytes) | SHA256 |
|---|---|---|
| `model.gguf` | `2012012192` | `cb1c18a9987c1944400c9173099918cefa49149cebaed5e3955fb4e156a0cefe` |
| `mmproj-f16.gguf` | `668227136` | `044a0ea136cca70711ae16e23b24d754b44eab6f2462d187aee4d7c7a9503d36` |
| `Modelfile` (LF) | `168` | `be1883aab5299aa4f3a20d55cd79f05c1951ff82720153ef3a6cd439432aa606` |

When imported into Ollama `0.40.16` with `ollama create qwen35-lora015:q8_0 -f Modelfile`, the resulting `/api/tags` digest is:

```text
af8ccad2a0310ca414941b889ed26ead964521353ce367b687cac1deeff803a0
```

---

## 3. Exact `Modelfile`

Save with LF line endings (`\n`, 168 bytes) in the same directory as `model.gguf` and `mmproj-f16.gguf`:

```dockerfile
FROM ./model.gguf
FROM ./mmproj-f16.gguf
RENDERER qwen3.5
PARSER qwen3.5
PARAMETER presence_penalty 1.5
PARAMETER temperature 1
PARAMETER top_k 20
PARAMETER top_p 0.95
```

### Interaction Between `Modelfile` and Per-Request Options

- `RENDERER qwen3.5` and `PARSER qwen3.5` are required by Ollama `0.40.16` so `/api/chat` formats Qwen 3.5 prompts and parses `<think>...</think>` blocks cleanly.
- `temperature` and `seed` are **always overridden** on every `/api/chat` and `/api/generate` request by the application (`temperature = 0.0`, `seed = 42`).
- `top_p` and `top_k` are **not** sent in request `options` when `sql_think_top_p = 0.0` and `sql_think_top_k = 0` (the active profile values); at `temperature = 0.0`, `llama.cpp` performs greedy decoding.
- `presence_penalty 1.5` is **not** overridden by request `options`, so the Modelfile's `presence_penalty 1.5` remains active during generation and must be preserved verbatim.

---

## 4. Ollama Runtime Version

| Property | Value |
|---|---|
| Required Ollama version | `0.40.16` |
| Download source | Official GitHub release `v0.40.16` (`https://github.com/ollama/ollama/releases/tag/v0.40.16`) |
| Runner backend | Bundled `llamacpp` runner |
| Loopback endpoint | `http://127.0.0.1:11434` (loopback hosts `127.0.0.1`, `localhost`, `[::1]` only) |

`scripts/run_submission.py` pins `PINNED_RUNTIME_VERSION = "0.40.16"`, verifies `GET /api/version` against this pin during `check`, and writes `[model] runtime_version = "0.40.16"` into every question's `config.local.toml`; `check_model()` in `src/genai_skopje/model/guard.py` refuses to start if `GET /api/version` differs from `[model] runtime_version`.

---

## 5. OCR Models (Disabled in Submission Profile)

The repository supports optional deterministic ONNX OCR (`doc_ori.onnx`, `det_server.onnx` or `det_mobile.onnx`, `textline_ori.onnx`, `mixL.onnx`, `mixL.yml`).

In the active submission profile (`profiles/submission.toml`):

- `[readers] ocr_models_dir = ""`
- `[readers] ocr_models_sha256 = ""`

**No OCR model files are required or loaded**, and `onnxruntime` (needed only by the optional OCR) is not in `requirements.txt` and is not installed. `scripts/run_submission.py check` explicitly verifies that `ocr_ready()` returns `False` with `ocr_dir=<empty>` unless `--ocr DIR` is passed.

---

## 6. Settings Affecting Output and Where the Code Reads Them

### 6.1 Profile Pin and Per-Question Config Assembly

| Setting / Input | Active Value | Where Read in Code |
|---|---|---|
| `#model NAME DIGEST` (line 1 of `profiles/submission.toml`) | `qwen35-lora015:q8_0`, `af8ccad2...803a0` | `read_profile()` and `config_text()` in `scripts/run_submission.py` |
| Profile run hash (default `[model]`, LF checkout) | `d07e84ba47fb30a735fa934f7fbbf098685a0b3191f5221a665ee4dd377ad9a9` | `RunSettings.run_hash()` in `src/genai_skopje/answering/config.py`; verified by `check()` in `scripts/run_submission.py` |

### 6.2 `[model]` Settings (`src/genai_skopje/model/settings.toml` + Runner Overrides)

Loaded and validated by `load_model_settings()` in `src/genai_skopje/model/config.py`.

| Setting | Active Value | Effect on Output / Enforcement | Where Read / Enforced |
|---|---|---|---|
| `endpoint` | `http://127.0.0.1:11434` | Loopback-only HTTP server URL (no proxy, no redirects) | `_endpoint()` in `src/genai_skopje/model/config.py`; `ModelServer._request()` in `src/genai_skopje/model/server.py` |
| `name`, `digest`, `runtime_version` | `qwen35-lora015:q8_0`, `af8ccad2...`, `0.40.16` | Exact model and server pin; run refused on mismatch | `check_model()` in `src/genai_skopje/model/guard.py` |
| `max_parameters` | `3000000000` | Refuses any model with `general.parameter_count > 3B` | `_CAPS` in `src/genai_skopje/model/config.py`; `check_model()` in `src/genai_skopje/model/guard.py` |
| `allowed_quantizations` | `["F16", "Q8_0"]` | Refuses lower-precision quantizations | `check_model()` in `src/genai_skopje/model/guard.py` |
| `require_full_gpu` | `true` (or `false` with `--allow-cpu`) | Refuses partial/CPU load unless `--allow-cpu` is set | `check_loaded()` in `src/genai_skopje/model/guard.py`; written by `config_text()` in `scripts/run_submission.py` |
| `num_ctx` | `16384` | Context window sent on every load/chat/generate call | `ModelServer.load()`, `chat()`, `generate_raw()` in `src/genai_skopje/model/server.py`; `_allowance()` in `src/genai_skopje/model/call.py` |
| `temperature` | `0.0` | Greedy decoding on every call | `ModelServer.chat()` and `generate_raw()` in `src/genai_skopje/model/server.py` |
| `seed` | `42` | Fixed RNG seed sent on every call | `ModelServer.chat()` and `generate_raw()` in `src/genai_skopje/model/server.py` |
| `think` | `false` | Default thinking flag (overridden per call by SQL/family routes) | `ModelServer.chat()` in `src/genai_skopje/model/server.py` |
| `per_call_max_tokens`, `min_call_tokens` | `1024`, `128` | Default per-call `num_predict` cap and minimum budget threshold | `_allowance()` in `src/genai_skopje/model/call.py` |
| `max_calls`, `max_tokens` | `15`, `12000` | Hard per-question competition caps (cannot be raised) | `_CAPS` in `src/genai_skopje/model/config.py`; `run_questions()` in `src/genai_skopje/answering/run.py`; `QuestionBudget` in `src/genai_skopje/budget.py` |
| `context_margin_tokens`, `estimate_scale` | `256`, `1.0` | Prompt-fit safety margin and token estimate multiplier | `_budgeted_call()` and `_allowance()` in `src/genai_skopje/model/call.py` |
| `request_timeout_seconds` | `1800` (runner override; default `300`) | HTTP read timeout per model call (important for CPU runs) | `ModelServer._request()` in `src/genai_skopje/model/server.py`; set in `config_text()` in `scripts/run_submission.py` |
| `keep_alive` | `"6h"` | Keeps model resident in memory between calls | `ModelServer.load()`, `chat()`, `generate_raw()` in `src/genai_skopje/model/server.py` |
| `transport_retries`, `retry_wait_seconds` | `1`, `10.0` | Retries on 5xx/timeout/connection drop (counts against budget) | `_budgeted_call()` in `src/genai_skopje/model/call.py` |
| `chat_role_template`, `chat_assistant_prefix`, `think_start_tag`, `think_end_tag`, `chat_stop_tokens` | Qwen ChatML (`<\|im_start\|>`, `<think>`, `<\|im_end\|>`) | Delimiters for raw continuation when force-closing truncated thinking | `ModelServer.chat_template()` and `ChatTemplate.render_closed_thinking()` in `src/genai_skopje/model/server.py` |

### 6.3 `[answering]` and `[vision]` Model-Interaction Settings

Defaults in `src/genai_skopje/answering/settings.toml` and `src/genai_skopje/vision/settings.toml`, overridden by `profiles/submission.toml`, loaded by `load_run_settings()` in `src/genai_skopje/answering/config.py`.

| Setting | Active Value | Effect on Model Calls | Where Read in Code |
|---|---|---|---|
| `max_calls_per_question` | `10` (`question_max_calls = 11` with vision) | Answering call budget per question | `RunSettings.max_calls` / `question_max_calls` in `src/genai_skopje/answering/config.py`; `run_questions()` in `src/genai_skopje/answering/run.py` |
| `sql_think`, `sql_think_first_turn_only` | `true`, `true` | Enables thinking only on Turn 1 of the SQL agent | `answer_with_sql_agent()` in `src/genai_skopje/sql/agent.py` |
| `sql_think_force_close`, `sql_think_max_tokens` | `true`, `3072` | Caps thinking call at 3072 tokens; if cut mid-thought (`done_reason = "length"`), continues via `generate_raw()` with `</think>` closed | `answer_with_sql_agent()` in `src/genai_skopje/sql/agent.py`; `src/genai_skopje/sql/loop.py` |
| `sql_think_temperature`, `sql_think_top_p`, `sql_think_top_k` | `0.0`, `0.0`, `0` | All disabled (0); SQL thinking uses `[model]` greedy `temperature = 0.0`, `seed = 42` | `answer_with_sql_agent()` in `src/genai_skopje/sql/agent.py`; `budgeted_chat()` in `src/genai_skopje/model/call.py` |
| `family_think` | `false` | Family answer calls run without thinking | `src/genai_skopje/families/answer.py`, `src/genai_skopje/families/by_part.py` |
| `family_answer_mode`, `family_answer_program_providers` | `"program"`, 11 deterministic providers | Routes 11 families to zero-LLM deterministic program answers; remaining 7 families and legacy fallback use the model | `src/genai_skopje/families/answer.py`, `src/genai_skopje/families/by_part.py` |
| `[vision] enabled`, `max_calls_per_question`, `max_tokens_per_call` | `true`, `1`, `512` | Uses the same Ollama model (`mmproj-f16.gguf`) for at most 1 image description call when needed | `_capable()` and `_answer()` in `src/genai_skopje/answering/run.py`; `src/genai_skopje/vision/prepare.py`, `describe.py` |
| `[readers] ocr_models_dir`, `ocr_models_sha256` | `""`, `""` | Keeps ONNX OCR disabled | `load_reader_settings()` in `src/genai_skopje/config.py`; `ocr_ready()` in `src/genai_skopje/readers/ocrengine.py` |

### 6.4 Ollama Server and Concurrency Settings (Outside the Repo)

These environment variables and runner flags are not read by `genai_skopje` directly, but they affect numerical stability and output reproducibility inside Ollama / `llama.cpp`:

| Setting | Recommended / Used Value | Effect |
|---|---|---|
| Runner `--slots` (`scripts/run_submission.py`) | `1` (default, most stable) | Number of concurrent question subprocesses. With `--slots 1`, requests are strictly serialized with no parallel batching. Raising `--slots` (e.g. `2`) overlaps CPU parsing with inference for speed, but can cause visible differences between runs. |
| `OLLAMA_NUM_PARALLEL` | `1` (recommended, most stable) | Disables concurrent request batching inside Ollama. Concurrent batched decoding in `llama.cpp` changes floating-point reduction order and can cause visible run-to-run differences in SQL and answers even with `temperature = 0.0` and `seed = 42`. |
| `OLLAMA_KV_CACHE_TYPE` | Unset (default `f16`) | Do not quantize the KV cache (e.g., `q8_0`/`q4_0`), as it changes logits and outputs. |
| `OLLAMA_FLASH_ATTENTION` | Unset (Ollama `0.40.16` default) | Keep default; toggling flash attention changes matrix accumulation order. |
| GPU vs CPU execution | 100% GPU (`require_full_gpu = true`) or CPU (`--allow-cpu`) | CPU and GPU floating-point kernels (and different GPU architectures/CUDA drivers) can visibly change multi-turn SQL queries and final answers despite greedy decoding (`temperature = 0.0`, `seed = 42`). |
