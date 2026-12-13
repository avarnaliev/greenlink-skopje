# Technical Approach

*(Portal Criterion: Technical Approach — 35 points)*

`GenAI-Skopje` runs on Python 3.12 with **zero third-party runtime dependencies** (`pyproject.toml`, Apache License 2.0) and automated tests enforcing at least **99% branch coverage**. Paths, model pins, reader caps, retrieval weights, and packing budgets are all externally configured.

## 1. Safe Streaming Ingestion and Deterministic Computation

The readers package (`genai_skopje.readers`) dispatches parsers by magic bytes and content sniffing (`65,536` bytes), verifying each file's size and SHA256 before reading. Supported formats cover plain text, Markdown, delimited tables, JSON (streamed above `20 MiB`), GeoJSON, CityJSON, `.xlsx`, and `.ods` workbooks (preserving stored and displayed values). Defensive rules reject XML entities and external DTDs, separately cap XML nesting depth at `200`, limit archive expansion (`10,000` members, `1 GiB` member, `4 GiB` total, ratio `200`), and bound expanded `.ods` cells (`1,000,000`). External caching keys pieces and indexes by SHA256, reader version, settings, and code hash. The geometry module (`genai_skopje.geo`) implements WGS84 to British National Grid (Helmert and transverse Mercator) and planar polygon area for Train verification; another coordinate system requires new code.

## 2. Isolated Hybrid Retrieval and Budgeted Packing

The retrieval package builds per-source SQLite FTS5 indexes (full FTS5/ID index up to `50,000` pieces; larger sources store compressed text and key/categorical values), isolated to each question's declared sources. Queries combine exact matches (weight `3.0`), IDs (`2.0`), BM25 (`1.0`), and filename stems (`1.0`) via Reciprocal Rank Fusion (`rrf_k = 60`, `top_k = 20`). Packing allocates `4,800` evidence tokens and `1,000` guide tokens with labelled spreadsheet cells (`E<n>:<COL>`) and up to `2` follow-up rounds (`3` requests/round, `12` cells/request, `2,000` tokens total).

## 3. Guarded Inference and Phase 1 Benchmark State

Inference enforces a model server on the same machine via loopback, pinned to exact model digest and runtime version, allowing at most `3B` parameters, `F16`/`Q8_0` weights, full GPU execution, `16,384` context, greedy decoding (`temperature 0`, `seed 42`), and per-question budgets (`15` calls max, `6` default; `12,000` generated tokens max) in a resumable log (`run.jsonl`).

With one 1.7B `Q8_0` Apache-2.0 model:

- **Development benchmark:** Alongside `9` Train examples, `47` Train-only questions split into `32` tuning (`dev.csv`) and `15` holdout (`holdout.csv`); on the `32` `dev.csv` questions, it scored `0.158` (`v1`) and `0.072` (`fair`).
- **Phase 1 assessment (`17.11.2026`):** Run on one rented cloud GPU (owner-approved, about an hour, `~1.7` GPU units), indexing `122` of `161` referenced Test sources and answering `597` of `600` questions; first public score `0.103` (`0.102678433`, rank `83` on the public Test subset).
- **Next step:** Add permissive readers (Apache 2.0, MIT, BSD, or stdlib) for the remaining `39` Test sources across formats listed in `README.md` (HTML, XML, SQLite/GeoPackage, ZIP, PDF, rasters, point clouds, IFC).
