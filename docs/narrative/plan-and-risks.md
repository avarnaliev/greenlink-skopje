# Implementation Plan and Risks

## Work Plan Before the 13.12.2026 Submission Deadline

1. **Expand Permissive Source Readers:** Close the coverage gap on the `39` currently unsupported Test sources across the formats noted in `README.md` (`HTML`, XML documents, SQLite, ZIP archives, PDF, rasters, point clouds, and IFC) using Python 3.12 standard-library modules where feasible and owner-approved Apache 2.0, MIT, or BSD packages where specialized decoding or non-generative OCR is needed.
2. **Iterative Retrieval, Packing, and Answering Improvements:** Measure every prompt, retrieval, and packing change on `Train.csv` (`9` examples) and `dev/dev.csv` (`32` questions), gating submission candidates on `dev/holdout.csv` (`15` questions) while keeping `>= 99%` branch coverage and challenge limits (`<= 3B` parameters, `<= 15` calls, `<= 12,000` tokens).
3. **Final Narrative Completion:** Incorporate owner-supplied Skopje facts and exact Funding Portal field limits ahead of the `13.12.2026` deadline.

## Subsequent Skopje Prototype Plan

`[TODO: owner — Subsequent programme stages, milestones, timeline, deliverables, budget/resource breakdown, and City of Skopje prototype plan]`

## Key Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Unpublished licence on the City of Skopje GIS portal | Restrict prototype access strictly to read-only exploration; `[TODO: owner — secure formal data-use permission before operational use]`. |
| Unreadable or scanned municipal records (PDF, rasters, images) | Content-sniffed safe readers, planned non-generative permissive OCR (subject to owner approval), and explicit abstention (`no_source_text`) when sources cannot be read. |
| Small-model arithmetic, unit, or spatial-projection mistakes | Add dedicated Skopje projection code alongside planar area math (`genai_skopje.geo` currently covers British National Grid only), surface stored vs. displayed cell values, and allow bounded workbook follow-ups. |
| Cloud GPU budget or session overrun | Designed to run on any machine with a suitable GPU; not yet run on our own hardware. Our 600-question Test run used one rented cloud GPU for about an hour (`~1.7` GPU compute units), guarded by pre-run balance checks, resumable `run.jsonl`, and an out-of-tree watchdog (`remote_guard.py`). |
