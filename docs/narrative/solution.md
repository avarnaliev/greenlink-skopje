# Solution Overview

`GenAI-Skopje` is an open-source (Apache License 2.0) Phase 1 municipal multi-source question-answering engine serving as the groundwork for an AI helper that links building permits and urban plans with the City of Skopje's Green Cadastre. Built without external runtime dependencies, it is designed to run on any machine with a suitable GPU; not yet run on our own hardware (our Test run used one rented cloud GPU for about an hour, `~1.7` GPU compute units), and pairs answers with structured source locators converted from the labels the model cites.

The solution operates as a four-stage pipeline:

1. **Content-Sniffed Ingestion and Locators:** Sources are verified against manifest sizes and SHA256 hashes, then dispatched by file content rather than file extension. `genai_skopje.readers` streams large files (JSON above 20 MiB) and extracts indexed pieces across plain text, Markdown, CSV and GTFS tables, JSON, GeoJSON, CityJSON, `.xlsx`, and `.ods` workbooks (capturing stored and displayed cell values and dates). Separately, `genai_skopje.geo` implements WGS84-to-British-National-Grid transformation (7-parameter Helmert and transverse Mercator, ~5 m) and planar polygon area calculation for Train-case benchmark verification; supporting Skopje's coordinate system will require new code.
2. **Source-Isolated Hybrid Retrieval:** Each source is indexed per file with SQLite FTS5 full-text search alongside exact value, identifier, and column metadata, combined with query-time boosts for sources named in the question. Retrieval runs strictly over the sources assigned to the active question, preventing cross-case contamination.
3. **Token-Budgeted Evidence Packing and Workbook Follow-Ups:** Ranked pieces and source guides are packed deterministically within strict token budgets (4,800 evidence tokens and 1,000 guide tokens). Workbook rows expose per-cell labels (`E<n>:<COL>`), and the model may request up to two follow-up rounds of specific sheets or cell ranges when initial excerpts are insufficient.
4. **Guarded Same-Machine Inference and Locator Formatting:** A single open-weight 1.7-billion-parameter generative model (`Q8_0` 8-bit quantization, Apache License 2.0) runs behind a model server on the same machine as the program over loopback (`127.0.0.1`, `localhost`, or `[::1]`). The model outputs structured JSON referencing packed labels (with numeric fallback matching when none are cited), which code formats into `SOURCE_ID | original file, locator | supported claim` lines without independently verifying claim support; when no non-guide sources are readable and guides do not answer, the system abstains with no evidence lines.

## Missing Owner Inputs

- `[TODO: owner — Primary municipal user roles and City of Skopje departments targeted for adoption]`
- `[TODO: owner — Planned user interface or workflow integration inside municipal permit and GIS review processes]`
- `[TODO: owner — Planned scope of Macedonian-language, Cyrillic, and multilingual municipal documents]`
