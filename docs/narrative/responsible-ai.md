# Responsible AI, Governance, and Licensing

`GenAI-Skopje` enforces operational, privacy, and licensing rules in runtime code rather than relying on manual convention alone.

## Groundedness and Honest Abstention

The system prompt (`src/genai_skopje/answering/prompts/system.txt`) instructs the model to answer only from supplied sources and cite packed labels (`E<n>`, `E<n>:<COL>`, `G<n>`). Deterministic code converts valid cited labels into source locators (`SOURCE_ID | original file, locator | supported claim`)—and matches numbers via `fallback_citations` when no label is cited—without independently verifying whether the claim proves the answer. Post-processing (`postprocess.py`) only deletes formatting characters and never adds text. When none of a question's non-guide sources can be read and guides do not answer it, the system returns `no_source_text` with no evidence; in the `17.11.2026` Test run, `82` answers stated that supplied sources could not be read.

## Privacy, Same-Machine Model Server, and Parser Security

- **Same-machine model server and owner-approved cloud runs:** `genai_skopje.model.config` restricts endpoints to loopback addresses (`127.0.0.1`, `localhost`, `[::1]`) so the model server runs on the same machine as the program, and `genai_skopje.model.guard` enforces pinned model/runtime identity and `<= 3B` / `F16`/`Q8_0` / full-GPU checks; the Phase 1 Test run executed on a rented cloud GPU machine with explicit owner approval per run. Municipal documents are never transmitted to external cloud systems without explicit owner authorization.
- **Minimal logging:** `run.jsonl` records only counts and short codes (plus run metadata hashes)—never question text, source content, personal data, or credentials.
- **Defensive parsing:** Readers reject XML entities and external DTDs, separately cap XML nesting depth (`max_markup_depth = 200`), and enforce archive decompression limits (`max_zip_ratio = 200`).

## Reproducibility, Anti-Leakage, and Permissive Licensing

Inference pins model digest, server runtime version, `temperature = 0.0`, `seed = 42`, and hard per-question limits (`<= 3B` parameters, `<= 15` calls, `<= 12,000` generated tokens). Test sources are used for inference only; local tuning and gating use `Train.csv` and `47` Train-only questions (`dev.csv` and `holdout.csv`). The City of Skopje's GIS portal is accessed read-only and solely for prototyping pending a published licence. All project code is under **Apache License 2.0**, dependencies use **Apache 2.0, MIT, or BSD** only (never GPL, LGPL, AGPL, MPL, or CC-BY-NC), and `SourceManifest.csv` attribution is preserved.

## Missing Owner Inputs

- `[TODO: owner — Human-in-the-loop municipal governance policy confirming advisory-only use (no automated permit rejection/approval)]`
- `[TODO: owner — Planned bias, accessibility, and Macedonian/multilingual evaluation for the Skopje prototype]`
