# Reproduction Guide (`REPRODUKCIJA.md`)

This guide describes how to reproduce a validated `Submission.md` from a clean machine using only local files and the pinned local model server.

- **Network access:** required only once to install Python wheels from `requirements.txt` (hash-verified) and to obtain Ollama `0.40.16`. Inference runs strictly offline against loopback (`http://127.0.0.1:11434`, no proxy, no HTTP redirects).
- **Single generative model:** `qwen35-lora015:q8_0` (`1,881,825,088` language parameters in `Q8_0` + unmodified `F16` vision projector; see [`MODELI.md`](MODELI.md)).
- **OCR:** disabled in the submission profile (`profiles/submission.toml`), so no OCR weights are needed. `onnxruntime` is not in `requirements.txt` and is not installed; the OCR is optional and the submission never loads it.

---

## 1. Requirements

### Software

- **OS:** Linux (`x86_64`) or Windows (`AMD64`).
- **Git:** needed only for the clone path (Option A in Step 1; clone with `core.autocrlf=false` so all prompt files stay LF); not needed when the repository comes as an archive.
- **Python:** **Python 3.12** (required by the pinned `cp312` wheel hashes in `requirements.txt`).
- **Ollama:** **version `0.40.16`** (pinned in `scripts/run_submission.py` as `PINNED_RUNTIME_VERSION`, checked before inference and passed to `[model] runtime_version` for the model guard; see [`MODELI.md`](MODELI.md)).

### Hardware and Disk

| Resource | Minimum | Recommended | Notes |
|---|---|---|---|
| RAM | 16 GB | 32 GB+ | Model + `num_ctx = 16384` KV cache takes ~2.6 GB with `OLLAMA_NUM_PARALLEL=1` (up to ~5.9 GB with Ollama's default parallel slots); per-question workers parse SQLite, GeoJSON, GeoTIFF, and LAS files. |
| GPU (optional) | None (`--allow-cpu`) | >= 8 GB VRAM | 100% GPU offload uses ~2.6 GB VRAM with `OLLAMA_NUM_PARALLEL=1` (up to ~5.9 GB with default parallel slots). Without `--allow-cpu`, the runner requires 100% GPU offload. |
| Disk space | 12 GB free | 15+ GB free | Repo + `.venv` (~0.5 GB), local model weights + Ollama blob store (~5.5 GB), dataset unpacked (~1.5 GB), cache (`--cache`, ~2.5–4 GB; runner pauses below 2.0 GB free), work + output (~0.5 GB). |

### Observed CPU Runtime per Question

Measured on 600 questions in a clean CPU-only run (`--allow-cpu --slots 2`, Ollama `0.40.16`, `qwen35-lora015:q8_0`, the version 3.12 profile with hash `cd31317100c30b7ed17b2e4be4cd5359f01b510530e5a085dcdc5b53d7df8caf`; version 4.12 adds program answers for more families, see `profiles/submission.toml`) on a 32-core / 64-thread workstation CPU (all 600 exited with code `0`):

| Metric | Time per question (s) |
|---|---:|
| Minimum | 3.0 |
| 25th percentile (p25) | 6.0 |
| Median (p50) | 21.0 |
| Mean | 52.1 |
| 75th percentile (p75) | 72.1 |
| 90th percentile (p90) | 138.1 |
| 95th percentile (p95) | 231.2 |
| Maximum | 612.5 |

Measured on those 600 questions, elapsed wall-clock time at `--slots 2` was `15,666 s` (~4.35 hours, ~26.1 s/question wall clock), and cumulative per-question time was `31,277 s` (an **estimate** of ~8.7 hours at `--slots 1`, extrapolated from the two-slot measurement). Questions answered by deterministic program families finish in ~3–15 s; multi-turn SQL and linked-table questions that make several model calls take 1–10 minutes each on CPU. On a desktop GPU (>= 8 GB VRAM) wall-clock time is much shorter; on a slower CPU, the default `--hours 24` limit may not be enough to finish every question in one invocation—simply re-run the exact same `run` command and it will resume where it stopped without re-running already-answered questions.

---

## 2. Step-by-Step Instructions

### Step 1: Obtain the Code (LF Line Endings Required)

Prompt files and configuration files are hashed as UTF-8 LF text.

**Option A — From a git repository or git bundle:**

Clone with `core.autocrlf=false` so tracked files keep LF line endings:

```bash
git clone -c core.autocrlf=false <REPO_OR_BUNDLE_URL> genai-skopje
cd genai-skopje
```

Take the expected 40-character lowercase hex commit SHA from the submission release note (external to the clone) and pass `--head <COMMIT>` in Steps 5 and 6 to verify the checkout against it. Do not edit tracked files: any modified tracked file is refused by `check` even when `--head` is omitted.

**Option B — From a source archive (no `.git` directory):**

Unpack the source archive (preserving LF line endings) and enter the unpacked directory (`cd genai-skopje`). **Omit `--head`** in Steps 5 and 6: passing `--head` when there is no `.git` directory causes `check` to fail with a message instructing you to omit `--head`.

### Step 2: Create the Python 3.12 Virtual Environment and Install Pinned Packages

Install **only** `requirements.txt` with `--require-hashes` (do not install `requirements-dev.txt` for inference).

**Linux / macOS:**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements.txt
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements.txt
```

### Step 3: Install Ollama `0.40.16` and Register the Local Model

1. Install Ollama **version `0.40.16`** (see [`MODELI.md`](MODELI.md) for the official release source).
2. Place `model.gguf`, `mmproj-f16.gguf`, and `Modelfile` (LF line endings) in a local directory `<MODEL_DIR>` and verify their SHA256 checksums against [`MODELI.md`](MODELI.md):
   - `model.gguf`: `cb1c18a9987c1944400c9173099918cefa49149cebaed5e3955fb4e156a0cefe`
   - `mmproj-f16.gguf`: `044a0ea136cca70711ae16e23b24d754b44eab6f2462d187aee4d7c7a9503d36`
   - `Modelfile`: `be1883aab5299aa4f3a20d55cd79f05c1951ff82720153ef3a6cd439432aa606`

   **Linux:**

   ```bash
   sha256sum <MODEL_DIR>/model.gguf <MODEL_DIR>/mmproj-f16.gguf <MODEL_DIR>/Modelfile
   ```

   **Windows (PowerShell):**

   ```powershell
   Get-FileHash <MODEL_DIR>\model.gguf, <MODEL_DIR>\mmproj-f16.gguf, <MODEL_DIR>\Modelfile -Algorithm SHA256
   ```

3. Start the Ollama `0.40.16` server bound to loopback (`127.0.0.1:11434`). For strictest determinism, set `OLLAMA_NUM_PARALLEL=1` before starting `ollama serve` (if Ollama `0.40.16` is installed side-by-side rather than on `PATH`, invoke its binary by path and optionally set `OLLAMA_MODELS` to isolate the model store):

   **Linux:**

   ```bash
   OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NUM_PARALLEL=1 ollama serve
   ```

   **Windows (PowerShell):**

   ```powershell
   $env:OLLAMA_HOST = "127.0.0.1:11434"
   $env:OLLAMA_NUM_PARALLEL = "1"
   ollama serve
   ```

4. In another terminal, import the model from `<MODEL_DIR>` and verify its digest:

   ```bash
   cd <MODEL_DIR>
   ollama create qwen35-lora015:q8_0 -f Modelfile
   ollama list
   ```

   Confirm `qwen35-lora015:q8_0` appears with digest prefix `af8ccad2a031` (full digest `af8ccad2a0310ca414941b889ed26ead964521353ce367b687cac1deeff803a0`).

### Step 4: Prepare the Challenge Data Folder (Read-Only)

Place the unpacked challenge files in `<DATA_DIR>`:

```text
<DATA_DIR>/
  Test.csv
  SourceManifest.csv
  sources/
    ...
```

Choose working directories (`<CACHE_DIR>`, `<WORK_DIR>`, `<OUT_DIR>`) **outside** `<DATA_DIR>`. The runner enforces this and never modifies `<DATA_DIR>`. They (as well as `<MODEL_DIR>`) may be placed either outside the cloned repository or inside it: the git cleanliness check inspects tracked files only (`--untracked-files=no`), so untracked work, cache, output, or model folders inside the clone do not block `check`, `run`, or resuming.

### Step 5: Pre-Flight Check (Zero Test Questions Executed)

Run `check` before inference. It verifies a clean git worktree (tracked files unmodified; and the commit matches `--head <COMMIT>` when supplied for a git clone), Python 3.12, package imports, the exact profile hash (`d07e84ba47fb30a735fa934f7fbbf098685a0b3191f5221a665ee4dd377ad9a9`), the pinned Ollama version (`0.40.16` in `scripts/run_submission.py`), the pinned model digest, model loading with `num_ctx = 16384`, OCR disabled, and all `Test.csv` source files against manifest byte sizes and SHA256 checksums.

- **From a git clone:** add `--head <COMMIT>` using the 40-character commit SHA from the submission release note.
- **From a source archive (no `.git`):** omit `--head`.
- **On a GPU with >= 8 GB VRAM:** omit `--allow-cpu` to require 100% GPU offload (keep `--allow-cpu` for CPU or partial-GPU runs).

**Linux:**

```bash
.venv/bin/python -X utf8 scripts/run_submission.py check \
  --data <DATA_DIR> \
  --cache <CACHE_DIR> \
  --work <WORK_DIR> \
  --out <OUT_DIR> \
  --allow-cpu
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\run_submission.py check `
  --data <DATA_DIR> `
  --cache <CACHE_DIR> `
  --work <WORK_DIR> `
  --out <OUT_DIR> `
  --allow-cpu
```

Confirm the final line is `CHECK OK` (exit code `0`).

### Step 6: Run Inference and Build `Submission.md` (One Command)

Run the exact same command with `run` instead of `check` (add `--head <COMMIT>` from the submission release note when running from a git clone; omit `--head` for an unpacked archive; adjust `--slots` and `--hours` as needed; `--hours 0` disables the wall-clock limit):

**Linux:**

```bash
.venv/bin/python -X utf8 scripts/run_submission.py run \
  --data <DATA_DIR> \
  --cache <CACHE_DIR> \
  --work <WORK_DIR> \
  --out <OUT_DIR> \
  --slots 1 \
  --hours 24 \
  --allow-cpu
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\run_submission.py run `
  --data <DATA_DIR> `
  --cache <CACHE_DIR> `
  --work <WORK_DIR> `
  --out <OUT_DIR> `
  --slots 1 `
  --hours 24 `
  --allow-cpu
```

- **Smoke test on a subset:** pass `--limit 20` to run the first 20 questions from `Test.csv` and verify the full pipeline end-to-end (including `Submission.md` generation and validation for those 20 questions).
- **Resuming after interruption or `--hours` timeout:** re-run the identical `run` command. Completed questions in `<WORK_DIR>` are skipped automatically.
- **Re-merging outputs without running more questions:** replace `run` with `merge`.
- **Windows junction safety note:** while questions are running, `<WORK_DIR>/q/<id>/data/sources` contains a directory junction pointing to `<DATA_DIR>/sources`. The runner removes all junctions automatically when each question ends and on exit. Never delete `<WORK_DIR>` with Windows PowerShell 5.1 `Remove-Item -Recurse` while a run is active.

### Step 7: Verify the Generated `Submission.md`

When `run` completes, `<OUT_DIR>` contains (exit code `0` = all questions answered normally and `Submission.md` validated; exit code `3` = `Submission.md` written and validated, with neutral fallback answers used for up to 20% of questions that still had no answer after one automatic retry — listed in `summary.json` under `fallback_count` / `fallback_ids` and printed on stdout; exit code `4` = `Submission.md` written and validated, but more than 20% of questions fell back, indicating the model server likely went down; exit code `1` = pre-flight check failed; exit code `2` = hard failure, budget exceeded, settings mismatch, or incomplete stop):

| File | Contents |
|---|---|
| `Submission.md` | Final submission in exact `Test.csv` order, UTF-8 LF, no BOM, already validated by `write-submission` |
| `predictions.json` and `predictions.json.sha256` | Structured JSON predictions (`ID -> {answer, evidence}`) and SHA256 |
| `run.jsonl` | Combined per-question audit log (`settings_hash`, `model_digest`, `runtime_version`, calls, tokens, counters) |
| `per_question.csv` | Per-question route, provider, call count, token count, runtime, and exit code |
| `summary.json` | Run summary (`profile_hash`, `settings_hash_ok`, `submission_ok`, `max_calls`, `max_tokens`, budget checks) |
| `check.txt` | Pre-flight check output |
| `logs/` | Per-question console logs (IDs and counts only; no question or answer text) |

To independently re-validate a full-test `Submission.md` against `<DATA_DIR>` (note: for a `--limit N` smoke test, `run_submission.py` already validates the `N`-question subset automatically and prints `Submission.md (subset): OK: N questions, every check passed.`):

**Linux:**

```bash
GENAI_SKOPJE_DATA_DIR=<DATA_DIR> PYTHONPATH=src .venv/bin/python -m genai_skopje validate <OUT_DIR>/Submission.md
```

**Windows (PowerShell):**

```powershell
$env:GENAI_SKOPJE_DATA_DIR = "<DATA_DIR>"
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m genai_skopje validate <OUT_DIR>\Submission.md
```

Confirm exit code `0` (`OK: <N> questions, every check passed.`) and verify in `<OUT_DIR>/summary.json` that:

- `profile_hash` equals `d07e84ba47fb30a735fa934f7fbbf098685a0b3191f5221a665ee4dd377ad9a9`
- `settings_hash_ok` is `true`
- `submission_ok` is `true`
- `over_15_calls_or_12000_tokens` is `[]`

---

## 3. Known Sources of Non-Determinism

All model calls enforce greedy decoding (`temperature = 0.0`) and a fixed seed (`seed = 42`), and all source readers, caches, SQLite queries, and the 11 program-answered families (`codetables`, `designs`, `ifc`, `inventory`, `trees`, `snapshots`, `geocat`, `classgrid`, `relstore`, `elevation`, `pagedcat`) are purely deterministic.

However, **model-generated answers are not guaranteed to be identical across runs and can visibly differ between two runs** (different phrasing, different SQL queries, or different outcomes on multi-turn questions). For the most stable results, run with a single worker slot (`--slots 1`, the default) and no concurrent server requests (`OLLAMA_NUM_PARALLEL=1`). Known sources of divergence are:

1. **CPU vs GPU and hardware/driver differences:** floating-point reduction order differs between CPU SIMD kernels and GPU CUDA kernels (and across GPU architectures or CUDA driver versions). Even with `temperature = 0.0`, a single changed token at a logit near-tie can cascade into visibly different SQL queries or answers.
2. **Parallel request batching (`--slots > 1` / `OLLAMA_NUM_PARALLEL > 1`):** when Ollama batches concurrent requests inside `llama.cpp`, matrix accumulation order varies with batch composition and timing, causing visible run-to-run differences. Always prefer `--slots 1` with `OLLAMA_NUM_PARALLEL=1` when reproducibility matters more than throughput.
3. **Ollama server defaults and runtime version:** changing Ollama version, enabling quantized KV cache (`OLLAMA_KV_CACHE_TYPE`), or toggling flash attention (`OLLAMA_FLASH_ATTENTION`) alters logits and outputs. Keep Ollama `0.40.16` with its default unquantized KV cache.
4. **Fine-tuning from scratch:** re-running LoRA training on a GPU will not produce bit-identical weights due to GPU training non-determinism; exact inference reproduction relies on the pinned `model.gguf` checksum in [`MODELI.md`](MODELI.md).
