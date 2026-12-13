# GenAI-Skopje

Question answering over municipal sources for the GenAI for Good Challenge: Cities Edition (IEEE Humanitarian
Technologies and UNDP), Phase 1 technical assessment, and the groundwork for a Green Infrastructure assistant for the
City of Skopje.

This repository holds code only. The challenge data is not included: each source keeps its own licence, recorded in
the challenge's `SourceManifest.csv`.

## Reproduction

- End-to-end reproduction from a clean machine to a validated `Submission.md`: [`REPRODUKCIJA.md`](REPRODUKCIJA.md)
- Model specification, SHA256 checksums, `Modelfile`, Ollama version, and setting map: [`MODELI.md`](MODELI.md)
- Pinned submission profile: `profiles/submission.toml`
- Single-command runner: `scripts/run_submission.py`

## What is here

| Module | Purpose |
|---|---|
| `genai_skopje.config` | Finds the data folder: `GENAI_SKOPJE_DATA_DIR`, else `[paths] data_dir` in `config.local.toml` |
| `genai_skopje.dataset` | Reads `Test.csv`, `Train.csv`, `SourceManifest.csv` and our own dev files into typed records, with clear errors |
| `genai_skopje.sources` | Resolves a source to its file inside `sources/`, checking the size (and, on request, the SHA256) |
| `genai_skopje.evidence` | Formats one evidence line: `SOURCE_ID \| original file, locator \| supported claim` |
| `genai_skopje.submission` | Writes `Submission.md` in the exact sample format, and checks a finished file |
| `genai_skopje.budget` | Enforces the per-question limits (15 model calls, 12,000 generated tokens) and writes the run log that proves them; a stopped run resumes from it |
| `genai_skopje.scoring` | An approximate local version of the challenge metric, for the Train examples and our dev files |
| `genai_skopje.sheets` | Reads one cell from an `.xlsx` (stored value) or `.ods` (stored and displayed value) workbook |
| `genai_skopje.geo` | WGS84 to British National Grid metres (OS Helmert and transverse Mercator), and polygon areas |
| `genai_skopje.locators` | Formats, parses and checks the locator part of an evidence line (cells, table headers/rows/cells `table N, row R, column C`, lines, sections, JSON Pointers, entities, archive members, PDF pages, page lines, and PDF tables `page P, table T` / `page P, table T, row R`) |
| `genai_skopje.readers` | Turns a source into pieces with locators: text, Markdown, CSV and GTFS tables, HTML, XML, XSD, GML, `.docx`, JSON, GeoJSON, CityJSON, `.xlsx` and `.ods` sheets (stored and displayed values, dates), PDF documents with a text layer, SQLite, GeoPackage, IFC, GeoTIFF rasters, LAS point clouds (LAZ: the header only), JPEG metadata, and ZIP archives; with the OCR configured, JPEG and PNG images and scanned PDF pages |
| `genai_skopje.vision` | Descriptions of images and scanned pages by the run's own model, at most one call per question by default, within the question's budget |
| `genai_skopje.retrieval` | Indexes each source (SQLite FTS5, exact values, IDs, a map of its columns) and ranks pieces for a question, over that question's own sources only |
| `genai_skopje.model` | A client of a local model server (loopback only), a guard that refuses any model or server other than the pinned one, and one model call within the question's budget |
| `genai_skopje.packing` | Packs a question's retrieved evidence for the model within token budgets, with labels that the code turns back into exact evidence lines; follow-up requests for sheets and cells |
| `genai_skopje.answering` | Answers the questions with the model: prompts, the JSON reply, citations turned into evidence lines, the loop of one question within its budget, the agent that plans with the structured data tools, runs that resume, and `predictions.json` |
| `genai_skopje.tools` | The contract between the model and the structured data tools: source catalogues, lookups, operations, their results and errors, and the plan the model returns (see Plan contract) |
| `genai_skopje.tools.scalar` | Deterministic executors for the 12 scalar operations (`difference` to `smallest`), closed unit dictionary for `per_unit`, and `make_executors(context)` registration |

The readers choose by content, not by file extension, and stream large files. XML is parsed without entities or
DTDs, and ZIP members are read in memory within size and ratio limits. Their limits are in
`src/genai_skopje/settings.toml`; override any of them under `[readers]` in `config.local.toml`. Formats not read
yet (XLSB, PPTX, VSDX and other OOXML/ODF packages without a reader such as ODT/ODP, JAR, EPUB, KMZ, non-IFC STEP,
rasters other than TIFF, the points of a LAZ file) are reported as unsupported.
Rasters, point clouds and images are read with the standard library only (round 012, 23.11.2026):
- A TIFF or BigTIFF (GeoTIFF) is read from its first image: strips and tiles, no compression, Deflate, LZW and
  PackBits, predictors 2 and 3, 8 to 32-bit integers and 32 or 64-bit floats, several bands, NoData (`GDAL_NODATA`),
  the GeoKeys and the transform of ModelPixelScale with ModelTiepoint, or ModelTransformation. JPEG, LERC, ZSTD and
  other compressions, and YCbCr with subsampled chroma, are unsupported. A tag the reader uses with a type or count
  its specification does not give is damaged.
- A LAS 1.0 to 1.4 file of point formats 0 to 10 is read with its CRS from the GeoKey or WKT records. A header whose
  point count is wrong is read to the end of the point records, with a note. A LAZ file gives its header, CRS and
  counts; its compressed points are unsupported.
- A JPEG gives its size and EXIF: dates, camera make and model, orientation, and GPS in decimal degrees. An EXIF value
  of another type or count is NULL with a note; EXIF whose structure is broken leaves the size only, with a note.
- Their limits (`max_raster_*`, `max_tiff_*`, `raster_block_pixels`, `max_las_*`, `las_*`, `max_gml_coordinates`,
  `max_image_header_bytes`) are in the same `[readers]` settings.
A file that starts with `%PDF-` is read with pypdf 7.1.1 (BSD-3-Clause), silenced: a page is cited as `page N`, a
page longer than `max_chunk_chars` as `page N, line L` or `page N, lines A-B` (the page's non-blank text lines,
from 1), and strictly column-aligned tables extracted from `layout` text resolve as `page P, table T` or
`page P, table T, row R` while keeping `PDF.read` unchanged. An encrypted PDF is unsupported; so is one without a
text layer (a scan) unless the OCR is configured (see OCR and image descriptions). One over `max_pdf_bytes`,
`max_pdf_pages` or `max_pdf_text_chars` is too large, and one pypdf cannot parse is damaged.
The retrieval settings are in `src/genai_skopje/retrieval/settings.toml`, overridable under `[retrieval]`.

### OCR and image descriptions

JPEG and PNG sources and scanned PDF pages are read by a deterministic ONNX OCR, with no generative model: it makes
no model call and generates no tokens. It is off until `ocr_models_dir` points at a folder with the five model files
(see Third-party models), from `[readers]` or `[paths]` in `config.local.toml` or `GENAI_SKOPJE_OCR_DIR` (which
wins), and `ocr_models_sha256` pins them; an empty or other pin refuses them and names the digest the folder has.

- An image is one page, cited as `page 1` or `page 1, line N`; a reader chosen for an image by its content keeps its
  own pieces, and the OCR lines follow them. Only a source's own image file is read, not images inside an archive.
- A PDF page whose text layer has fewer than `ocr_min_page_text_chars` characters is rendered with pypdfium2 and
  read by the OCR, at most `ocr_max_pages` pages per document; the lines it finds take the place of the page's own.
- Every array has a bound in the settings: an image over `ocr_max_image_bytes` or `ocr_max_image_pixels` is too
  large, a page is scaled down to `ocr_max_side`, and a text line wider than `ocr_rec_max_width` is read in windows.
- The OCR of one source has `ocr_timeout_seconds`. Out of time, an image is too large and a PDF keeps its own text
  layer with no OCR line at all, never a partial result.
- An OCR that cannot run (a missing package or model, a DLL that does not load, a folder that cannot be read, a
  failing session) leaves the source as without OCR and never stops a run. Whether the OCR can run is checked once
  per process and is part of the cache keys, so a read without OCR is not served once the OCR works.

The run's own model may also describe what is not text in an image or a scanned page, under `[vision]` (defaults in
`src/genai_skopje/vision/settings.toml`). At most `max_calls_per_question` descriptions (1 by default) per
question, only when the model server reports the `vision` capability, and only for an image whose OCR text is
shorter than `min_ocr_chars` or for a question with one of the `describe_words`. Each description is a call of the
question's budget, on top of the answering calls and never past 15; a description taken from the cache is counted
too. It is cited as `description` or `page N, description`. With `downscale_to_quota = true` (default), images at or
below quota go untouched while larger images are downscaled proportionally to fit the smaller of `max_image_pixels`,
`max_image_bytes` and the dynamic `num_ctx` token quota (recording `px_<w>x<h>_to_<nw>x<nh>` in `vision_resized`),
refusing with `vision_too_large` only when downscaling would push a side below `min_image_side` (naturally small
images that require no downscaling are kept). `max_decode_pixels` is strictly a RAM memory safety guard — the maximum
number of uncompressed pixels decoded into RAM at once — and never an upper limit on source image dimensions (for
JPEG, `image.draft("RGB", ...)` reduces the decoded buffer dimensions before `image.load()`, so the memory check
applies to the decoded pixels in memory).

### Packing

`genai_skopje.packing` turns the retrieved pieces of a question into the text the model reads, and calls no model
itself. Its limits are in `src/genai_skopje/packing/settings.toml`, overridable under `[packing]` (an unknown key or
a wrong type is an error): the evidence budget (4800 tokens), the guides' own budget (1000), the size of one piece,
the sheet overviews, header detection, projections, evidence lines and follow-ups. Tokens are estimated, not counted
by a model: every digit is one token, other characters 1/`chars_per_token` of one, plus `token_margin`.

- The pack lists the question's sources as `S1, S2, …` (with the sheet names of workbooks), the guides as `G1, …`,
  and the evidence as `E1, …`. A hit on a sheet row shows the whole row, each cell with its own label `E<n>:<COL>`;
  overviews of the first sheets show the columns whose headings the question names.
- `evidence_lines` turns the labels the model cites into evidence lines (`SOURCE_ID | file, locator | claim`) through
  the locators, so a line always points at the place the label came from; unknown labels are returned apart. When
  an answer cites none, `fallback_citations` matches its numbers (percents, thousands separators, signs, displayed
  rounding) to labelled values.
- The model may ask for more of a workbook as JSON (`{"requests": [{"kind": "sheet", ...}, {"kind": "cells", ...}]}`),
  within the follow-up limits of rounds, requests, cells and tokens. Other kinds are answered `not_yet`; each
  problem is reported by the request's position.

### Plan contract

`genai_skopje.tools` fixes the interface between the answering model and the structured data tools; it implements
no tool and calls no model. The model sees a catalogue of each source of its question (`SourceCatalogue`: a
workbook's sheets with their header rows, row and column labels, units, blocks and the markers their cells show, such
as `[z]`, and its numbered notes; a table's fields with their kinds and sample values) and returns a plan as JSON,
under the grammar of `plan_schema` (the model server's `format`, at most 1,500 characters):

```json
{"values": "stored",
 "steps": [{"id": "a", "do": "cell", "source": "S1", "sheet": "Results", "row": "Total", "column": "2032"},
           {"id": "b", "do": "cell", "source": "S1", "sheet": "Results", "row": "Total", "column": "2031"},
           {"id": "c", "do": "percent_change", "args": ["a", "b"]}],
 "answer": {"format": "number", "steps": ["c"], "decimals": 2}}
```

- Lookups: `cell`, `row`, `column` and `note` of a workbook; `record` (one field of the record whose `where`, written
  `field=value`, matches; `geometry` for its geometry) and `field` (a whole column) of a table. A source is named by
  its alias or file, a sheet by its name with case, spaces and diacritics folded. `values` says which number of a
  workbook cell lookups and operations use: `stored`, the stored float at full precision, or `shown`, the text the
  cell shows parsed as written (`2,198` is 2198); the dev recipes call the second `displayed`.
- Notes: a workbook's notes sheet holds a note's number in column A and its text in column B, down to the first row
  with an empty column A (`sheets.note_text`). The catalogue names that sheet (`notes_sheet`) and lists each note as
  `NoteEntry(number, text)`, its text cut to `catalogue_note_chars`; the model finds the number of the note it needs,
  such as the one that explains a marker, by that text and asks for it with a `note` lookup.
- Operations, a closed set named after the dev recipes in `dev/tools/recipes.py`: `difference`, `percent_change`,
  `share`, `ratio`, `ratio_to_base`, `pp_difference`, `per_unit`, `sum`, `mean`, `greater`, `largest`, `smallest`,
  `count`, `blank`, `distinct`, `duplicates`, `only_in_first`, `in_both`, `days_between`, `years_between`, `area` and
  `length` (units `m2`, `ha`, `km2`, `m`, `km`). `count` also counts a list of keys (`only_in_first`, `in_both`,
  `duplicates`); `area` and `length` give the total of a column of geometries, which no other operation takes;
  `days_between` and `years_between` take (start, end). An operand is an earlier step, or `q:<number>` when the
  question or its Context writes that number whole: `4,000`, `4000` and 4 000 with a no-break space are the same, a
  plain space never joins two numbers (`Top 5 100-metre segments` gives 5 and 100), decimals are compared as written
  (`4.000` is not `4`), and a number is never a part of a code, date or other number (`A1`, `km2`, `19.11.2026`,
  `1,5`). Never a number the model typed. The scale of `per_unit` comes from the catalogue's units.
- A value has a `Subject`: its source, sheet, block (the label of a block of stacked tables) and row, or its source
  and key; its column or year is its `heading`. A result carries what its operands share (`shared_subject`: the
  fields they share, "" for those that differ). `largest` and `smallest` carry the winning operand itself as
  `winner`, a `Value` or an earlier result, and the answer (B5) names the winner by it: `winner.heading` is the year
  of the largest cell of a row, `winner.subject.row` the row of the largest of results per row, and
  `winner.subject.block` the block of stacked tables that each have a row `Total`; `winner.cited` and `winner.unit`
  come with it. `largest` and `smallest` give the error `tie` only when the extreme value is equal across two or
  more candidates. A `list` answer may give a list of keys, the cells of a row or column, or the records a filter
  selects.
- `genai_skopje.tools.registry.load_toolset(context)` makes the tools of the tool modules that are there
  (`catalogue`, `lookup`, `columnar`, `scalar`, `table` and `geometry` under `genai_skopje.tools`) from one
  `ToolContext`: the data folder, the readers' and the tools' settings, the readers' cache folder, the sources by
  Source_ID and the run's open index store (`IndexStore`, or None). No tool reads global state: each module exports
  `make_executors(context)`, by lookup kind or operation name, and the catalogue module also `make_catalogue(context)`
  and `make_fit(context)`, which fits the catalogues of a question into their budget. A name no module executes yet
  is `not_available`; a name outside the contract, one registered twice, and a module that exports tools made at
  import time are refused.
- One index store per run, opened and closed by the run, never by a tool. The catalogue reads and writes its
  catalogues through it and puts every tool setting that shapes a catalogue (such as `catalogue_note_chars`) into its
  index fingerprint, so a changed setting builds the catalogue again. Without an index store, a tool that needs one
  is `not_available`.
- `parse_plan(data, catalogues, question, settings)` gives a `Plan`, or every error in the order of the plan as
  `ToolError` values with the closest labels, so the model can revise it. `error_text(error, settings)` is what the
  model reads, the model's own text and each label cut to `error_wanted_chars`; `log_code` (such as
  `unknown_row_at_2`) is all the run log keeps.
- `catalogue_text(catalogue)` is the text of a catalogue as the model reads it: a line per source, sheet, block, notes
  and field. The fitter of the catalogue package sizes this same text, so the budget it fits is the prompt's.
- A result cites its places as `Cited` locators that `format_locator` can write (a `Cell` per cell, a `Note`, a `Key`
  per record, a `Column` per whole column), so the evidence lines come from the executed plan.
- `genai_skopje.tools.geometry` (A6) executes `days_between`, `years_between`, `area` (`m2`, `ha`, `km2`) and
  `length` (`m`, `km`) using the standard library only. Date parsing uses ASCII digits only and accepts ISO 8601
  (`YYYY-MM-DD`, `YYYY/MM/DD`, with optional time and offset — taking the local calendar date written in the string
  without converting timezones), numeric day-first (`DD/MM/YYYY`, `DD.MM.YYYY`, `DD-MM-YYYY`, with optional time) and
  English named-month forms. Owner decisions (20.11.2026): dates do not depend on `stored`/`shown` mode (reading
  `stored` when it is a date string and falling back to `shown`, such as for `.xlsx` date cells whose `stored` is a
  serial float); ambiguous numeric dates (both parts ≤ 12, e.g. `04/05/2024`) are day-first, and month-first is
  accepted only when unambiguous (second part > 12, e.g. `04/20/2024`). Invalid dates and `end < start` return
  `bad_date`. `days_between` counts calendar days without the start day; `years_between` counts completed calendar
  anniversaries plus the fractional remainder of the next anniversary year. `area` (`Polygon`, `MultiPolygon`) and
  `length` (`LineString`, `MultiLineString`) measure directly in an explicit allowlist of metric projected CRS
  (British National Grid `EPSG:27700`, WGS84/ETRS89 UTM zones, European/national metric grids including `EPSG:3035`,
  `EPSG:3067`, `EPSG:3879` and `EPSG:6316`), reproject WGS84 (`EPSG:4326`, `OGC:CRS84`) via BNG inside a Great Britain
  polygon (excluding Ireland, Northern Ireland and northern France) and WGS84/UTM elsewhere (within `[-80°, 84°]`
  latitude and `±6°` half-span) and OSGB36 (`EPSG:4277`) via BNG inside Great Britain, and refuse Web Mercator
  (`EPSG:3857`), foot-based, out-of-domain or unknown CRS as `unsupported_crs`. Series and vertex counts are bounded by
  `geometry_max_items` and `geometry_max_vertices`.
- The limits are in `src/genai_skopje/tools/settings.toml`, overridable under `[tools]` (an unknown key or a wrong
  type is an error).
- `genai_skopje.tools.catalogue` builds the `SourceCatalogue` of `.xlsx` and `.ods` workbooks in one pass during
  indexing (sheet titles, merged cells, multi-row and repeated year headers, stacked blocks, row labels — using the
  primary label column when unique in a block, or joining all non-marker label columns with ` | ` when a block's row
  label repeats — units, cell markers and numbered notes), caches it in the retrieval index (`INDEX_VERSION = 3`,
  `IndexStore.catalogue`) and exports `make_catalogue` and `make_fit` (`catalogue_max_tokens`, water-filling row
  labels, shortening note texts down to `catalogue_min_note_words`, clearing titles and only then dropping trailing data
  sheets or falling back to a minimal skeleton while keeping sheet names and note numbers) for the registry.
- `genai_skopje.tools.scalar` implements `difference`, `percent_change`, `share`, `ratio`, `ratio_to_base`,
  `pp_difference`, `per_unit`, `greater`, `sum`, `mean`, `largest` and `smallest` via `make_executors(context)`:
  `shown` parses formatted numbers and percentages (`"25%"` as `25.0` with unit `"%"`), `sum`/`mean` use `math.fsum`
  over inputs of up to `scalar_max_values` items (skipping empty ones), `largest`/`smallest` return the winning operand
  as `winner` (tie only when the extreme value is equal), and `per_unit` scales via a closed general unit dictionary
  (reporting unknown units as `unknown_unit`).
- `genai_skopje.tools.table` implements `count`, `blank`, `distinct`, `duplicates`, `only_in_first` and `in_both` via
  `make_executors(context)`: `count` accepts `MANY`, `SERIES` or a `LIST` result (such as `only_in_first` or
  `duplicates`), `blank` and `distinct` accept `MANY` or `SERIES`, and `duplicates`, `only_in_first` and `in_both`
  operate on `SERIES` and return sorted canonical key tuples. Blank means `None`, `""` or whitespace-only text
  (broader than `dev/tools/recipes.py`, which treats only `None` and `""` as blank); `count`, `blank` and `distinct`
  return `0` on empty input, while `duplicates`, `only_in_first` and `in_both` return `empty` when a side has no
  non-blank keys. Keys compare in canonical text form across sources (integers and whole-valued floats such as `1` and
  `1.0` match `"1"`, other floats keep their shortest exact text, and strings are trimmed at the ends while preserving
  case); booleans and dates stay separate (`True != 1`), with the known limitation that a boolean `True`/`False` and
  text `"True"`/`"False"` in the same list result both render as `"True"`/`"False"`. Entries and distinct keys are
  streamed within `table_max_values` and `table_max_keys`.

`SourceCatalogue` is not packing's catalogue: packing's `catalogue_max_tokens` is the budget of the list of a
question's sources in the pack.

### Cache

Set a cache folder outside the repository and the data folder, with `GENAI_SKOPJE_CACHE_DIR` or `[paths] cache_dir`
in `config.local.toml`. The readers then keep the pieces of each source there (keyed by its SHA256, the reader
version, the settings and the code), and the retrieval keeps one index per source; both are rebuilt when any of
these change, and a damaged file is rebuilt. Without a cache folder nothing is written and every source is read
again. A full cache for the Test sources takes several GB.

## Setup

Python 3.12 or later. The package needs pypdf 7.1.1, numpy 2.5.5, pypdfium2 5.15.2, Pillow 13.0.0 and tzdata,
pinned with their hashes in `requirements.txt` (each with its licence); the test tools (and the runtime packages,
without hashes) are pinned in `requirements-dev.txt`. The OCR is optional: it also needs onnxruntime, installed
separately (it is not pinned here because its wheels bundle Eigen under MPL-2.0; the OCR was tested with 1.32.0). The
submission runs without it, with the OCR off (`ocr_models_dir` empty). With the OCR configured and onnxruntime missing,
the OCR is refused as unsupported ("onnxruntime is not installed"). The OCR packages are imported only when the OCR runs.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes --no-deps -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

Point the code at the unpacked challenge data (the folder with `Test.csv` and `sources/`):

```powershell
$env:GENAI_SKOPJE_DATA_DIR = "C:\path\to\challenge-data"
```

or create `config.local.toml` in the folder you run the commands from (it is ignored by git):

```toml
[paths]
data_dir = "C:/path/to/challenge-data"
```

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest --cov                                  # all tests; fails below 99% coverage
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m genai_skopje validate Submission.md           # exit 0 valid, 1 problems listed
.\.venv\Scripts\python.exe -m genai_skopje score-dev predictions.json       # approximate Train score, v1 and fair
.\.venv\Scripts\python.exe -m genai_skopje score-dev predictions.json --dev dev.csv   # Train and a dev file
.\.venv\Scripts\python.exe dev\tools\devset.py build                        # dev/dev.csv and dev/holdout.csv
.\.venv\Scripts\python.exe dev\tools\devset.py check --show                 # recheck them; print raw values
.\.venv\Scripts\python.exe dev\tools\smoke.py --set Train                   # run every reader; counts only
.\.venv\Scripts\python.exe dev\tools\retrieval_eval.py                      # retrieval recall on Train and dev
.\.venv\Scripts\python.exe dev\tools\packing_eval.py                        # packing counts on Train and dev
.\.venv\Scripts\python.exe -m genai_skopje answer --dev dev\dev.csv --out runs\dev-1   # answer with the model
.\.venv\Scripts\python.exe -m genai_skopje write-submission runs\test-1\predictions.json --out Submission.md
.\.venv\Scripts\python.exe -m genai_skopje calibration-report runs\dev-1\run.jsonl      # the token estimate
```

`smoke.py --set Train|Test` runs every reader over a source set and prints only aggregate counts (pieces, errors by
kind, locator and resolve checks, encodings, sources served from the cache), never file names or content.
`--resolve-sample N` sets how many pieces per source are resolved back (0 means all). `--no-cache` reads every source
again. `--details FILE` writes one line per source (ID, reader, counts, error kind) to a file outside the repository
and the data folder.

`retrieval_eval.py` measures retrieval on Train and `dev/dev.csv`: recall@1/3/5/10/20 and MRR by kind of gold
evidence (`--show` adds a line per question). `--holdout` uses `dev/holdout.csv` only, for the decision to submit.
`--test-index` builds or opens the indexes of the Test sources and prints only counts, sizes and times; it never opens
`Test.csv`.

`packing_eval.py` packs the evidence of every Train and dev question and prints aggregates only: the evidence tokens
(p50, p95, largest), the largest guides, the items included, dropped and cut, and how many gold workbook cells got a
cell label in the first pack. That last count does not include cells the model would get by a follow-up request.
`--holdout` uses `dev/holdout.csv` only. It calls no model and uses no cloud session.

`predictions.json` maps each Train (or dev) question ID to
`{"answer": "...", "evidence": ["SRC_... | file, locator | claim"]}`. With `--dev` (repeatable), `score-dev` prints an
overall score per set and one for all sets.

`score-dev` gives every score twice, as `v1` and `fair`. `v1` is the scorer before package P1. `fair` leaves out the
numbers and codes the question or its Context already gives, reads the sign of a change ("fell by 7.5" is -7.5), and
counts a leading yes/no only when punctuation follows it. The sign words, the comparatives ("7.5 lower"), the words
that stop the search for a sign ("up to 12"), the separators of number tokens such as dates or parcel numbers
("23/06/2026", "1234/5"), and the credit for a number given without its sign are under
`[scoring]` in `src/genai_skopje/settings.toml`; override them in `config.local.toml`. The known limits of both modes
are in the docstring of `genai_skopje.scoring`.

A dev file is our own question set with the columns of `Train.csv`. Each row may name Train sources only, must have an
answer and at least one evidence item, and each evidence item must start with the original file name of one of its
sources. An ID that appears in two sets is an error. Our dev files are built from `dev/questions.toml` by
`dev/tools/devset.py`; see [`dev/README.md`](dev/README.md).

Both commands exit with 2 on a usage or data error: a missing or non-UTF-8 file, malformed predictions, or an unset or
broken data folder. Tests that read the real challenge data run only when `GENAI_SKOPJE_DATA_DIR` is set.

Run `validate` before every submission. The writer checks the format of each evidence item, but only `validate` checks
that its `SRC_...` ID exists in `SourceManifest.csv`.

## The model and cloud runs

The model runs behind a local model server on the same machine. Its defaults are in
`src/genai_skopje/model/settings.toml`; override them under `[model]` in `config.local.toml`. The model's `name`,
`digest` and the server's `runtime_version` are empty in the repository and must be pinned there: before a run the
guard refuses a server or model that differs from the pins, has more than 3 billion parameters, is not in
`allowed_quantizations` (F16 or Q8_0 by default) or is not fully on the GPU. `max_calls`, `max_tokens` and
`max_parameters` can only be lowered. The defaults also fix deterministic decoding (temperature 0, seed 42, no
thinking) and the context of every call (`num_ctx`).

Every call is counted before it is sent and logged in the run log (`budget.RunLog`): one JSON line per event (`run`,
`call_start`, `call_finish`, `answer`), synced to disk, with counts and short codes only, never question text. A run
that stopped resumes from its log with the calls and tokens already used, and `budget.check_run_log` checks a finished
log against the limits.

### Answering

`answer` (`--train`, `--dev FILE`, `--holdout` or `--test`, with `--out DIR` and optionally `--limit N`) checks the
model against its pins, then answers each question and writes `run.jsonl` and `predictions.json` in `DIR`; the
prediction is on disk before its question is logged as answered. `--test` is never mixed with another set, and
`--holdout` is only for the decision to submit. A stopped run goes on from `DIR`; another model, other settings or
other prompts are refused. Exit codes: 0 all answered, 1 some questions without a usable answer, 2 a usage, data or
model error, 3 the model server is unavailable.

- For each question the model gets the packed evidence (see Packing) and the prompts in
  `src/genai_skopje/answering/prompts/`, and replies with one JSON object: the answer, the labels it cites with a
  short claim each, and optional requests for more of a workbook. The cited labels become evidence lines; when none
  is cited, the answer's numbers are matched to labelled values.
- The calls of one question stay within `max_calls_per_question` (8 by default, at most 15) and 12,000 generated
  tokens, follow-ups, repairs and the agent's calls included; an image description (see OCR and image
  descriptions) may add `[vision] max_calls_per_question` calls, never past 15. A reply that cannot be used is asked again once
  (`format_retries`). `pack_reject_bare_yes_no` is false by default since round 019b; when it is true, literal
  `Yes or No` / `Да или не` echoes and bare `Yes` / `No` replies to questions that are not structurally single-part
  boolean questions are rejected with `bare_yes_no` so the repair loop asks for a substantive answer. When the
  budget or the context runs out, the last usable answer stays.
- When none of a question's sources can be read, the model answers from the guides, or the answer is the honest
  `no_source_text` with no evidence. A question without a usable answer gets `unanswered_text`.
- Post-processing of an answer only deletes characters (spacing, Markdown, a leading `#`); it never adds text.
- The settings are in `src/genai_skopje/answering/settings.toml`, overridable under `[answering]`. On load, the
  instruction, question, evidence, guide and follow-up budgets must fit the context next to the generated tokens,
  and so must the agent's listing next to the tokens of its call.
- `write-submission` writes `Submission.md` in the order of `Test.csv` and replaces the file only when it passes the
  same check as `validate`. `calibration-report` compares the token estimate with the server's count and suggests an
  `estimate_scale`; nothing changes by itself.

### The agent (SQL v2 and legacy DSL)

With `[answering] agent = true` and `sql_agent = true` (both true by default since 22.11.2026), tabular sources run
through the read-only SQLite SQL v2 agent in `src/genai_skopje/sql/`, while pure-document questions (zero SQL tables)
route straight to the pack without spending SQL calls:

1. **Per-source SQLite materialization (`sql/store.py`, `sql/geometry.py`, stdlib `sqlite3` only):** CSV/TSV/GTFS
   `.txt`, GTFS and tabular `.zip` archives, SQLite, GeoPackage, GeoJSON attributes, JSON record arrays and uniform
   keyed dicts, XLSX/ODS workbooks (including multi-block sheets, `notes`, and cell `markers`), HTML `<table>` grids
   with `rowspan`/`colspan` expansion (`sql_html_tables = true`, citing `table N, row R, column C` / `table N, row R`
   while keeping the HTML document's text passages), and conservatively detected strictly column-aligned PDF tables
   (`sql_pdf_tables = true`, citing `page P, table T, row R` / `page P, table T` while keeping PDF text passages) are
   materialized with full-pass type inference, percentage unit tracking (`%`), and footnote `markers` separation into
   one read-only cached SQLite database per source under `<cache_dir>/sql/`.
   GeoJSON, GeoPackage WKB, and OGC EWKT columns whose CRS is in `sql/epsg_crs.toml` (geographic degrees with
   `geodesic_ok = true`, projected metres such as `EPSG:27700`, `EPSG:6316`, and `EPSG:32634`, and `EPSG:3857` Web
   Mercator inverse projection, per the decision of 27.11.2026) or carries an explicit WKT/PROJ linear unit gain
   pure-stdlib `geom_area_m2` and `geom_length_m` metric columns; unlisted or unknown CRS, `EPSG:4277` (OSGB36, where
   `geodesic_ok = false`), and `EPSG:3395` (`world_mercator`) yield `NULL`. When the session context supplies
   `CONTEXT_PROJ` for a code `X` with a linear unit different from `sql/epsg_crs.toml` (e.g. `EPSG:3909` in feet),
   `geom_area_m2` and `geom_length_m` for rows with bare code `X` are `NULL` (never recomputed or guessed, so they
   never disagree with `ST_Area`/`ST_Length`).
   Rasters, point clouds, GML and JPEG (`sql/raster.py`, `sql/gml.py`) become tables too, all or nothing per file:
   - a GeoTIFF gives `raster_info`, `raster_bands` (count, min, max, mean and sum per band, NoData excluded),
     `raster_blocks` (within `max_raster_block_rows`) and `raster_pixels` (within `max_raster_pixel_rows`).
     `pixel_area_m2` is `NULL` unless the CRS is projected with a known linear unit and is not a Mercator.
   - a LAS file gives `las_header`, `las_returns`, `las_classes`, `las_grid` and `las_points` (within
     `max_las_point_rows`); a LAZ file gives `las_header` and `las_returns` only, from its header.
   - a GML FeatureCollection gives one table per feature type: simple properties as columns, nested ones as JSON, and
     `geom_area_m2` and `geom_length_m` through `sql/geometry.py`. An explicit `srsName` on a geometry wins over the
     layer's; a GML the reader refuses gets no table.
   - a JPEG gives `image_metadata`, one row per file.
2. **Read-only SQL session (`sql/engine.py`):** attaches up to `sql_max_attach_sources` (`<= 9`) databases with
   `?mode=ro&immutable=1` (copying overflow sources into `:memory:`), enforces `PRAGMA query_only = ON`,
   `PRAGMA trusted_schema = OFF`, `SQLITE_DBCONFIG_DEFENSIVE`, a `SELECT`-only `set_authorizer`, `SQLITE_LIMIT_LENGTH`
   (`sql_max_value_bytes`), `SQLITE_LIMIT_SQL_LENGTH` (`sql_max_sql_length`), `SQLITE_LIMIT_EXPR_DEPTH`
   (`sql_expr_depth_limit`), a wall-clock progress timeout (`sql_timeout_ms`, `sql_progress_steps`), row limit
   (`sql_max_rows`), and result byte limit (`sql_max_result_bytes`). For GTFS feeds (`sql_gtfs_trips = true`), builds
   per-feed helper views with distinct prefixes across multi-feed ZIP subdirectories and sources: `{pfx}gtfs_trips`
   (one row per `trips` row with first/last stops, `>24:00:00` integer seconds, and `stop_count`),
   `{pfx}gtfs_active_services` (`calendar` + `calendar_dates` additions/removals), and `{pfx}gtfs_trip_stops`.
3. **Full source visibility and schema selection (`sql/schema.py`):** lists every source (SQL tables, mixed archives
   with non-tabular documents, guides, documents with `use_documents`, and unreadable sources). When GTFS helper views
   are active (`sql_gtfs_trips = true`), `render_schema` places `Helper views:` first in full (with sample rows and
   the date `JOIN` rule) for every feed and compacts raw `trips`, `stop_times`, `calendar`, and `calendar_dates`
   under `Other tables:`, unless every raw GTFS table belongs to a source listed by name only (package A); then the
   views are listed briefly after the full tables. On multi-table questions, ranks tables deterministically via
   BM25F/TF-IDF on titles plus
   column/categorical value matching (recording `sql_tables_shown` alongside `sql_tables` and `sql_schema_cut`) and
   prunes ultra-wide tables under tight budgets while preserving Unicode original headers and `_manifest`.
4. **Loop and Auto-Provenance (`sql/agent.py`):** runs up to `sql_max_steps` turns (with `sql_think`,
   `sql_think_first_turn_only`, `sql_max_tokens`, `sql_think_max_tokens`, token-bounded line-aligned history
   `sql_history_max_tokens`, and literal-preserving duplicate-query guards). Answers require at least one query
   returning non-null data from a source table; `SQLITE_READ` callbacks produce verified newest-first
   `SOURCE_ID | file, locator | claim` lines (dropping superseded exploratory `SELECT DISTINCT` queries).
5. **Answer check, date notes and source ranking (package A, 25.11.2026; no model involved):**
   - `answer_check` (true by default) checks every final answer, on the SQL route and in the pack, in
     `answering/checks.py`. Hard problems mark an answer that is surely wrong: an empty answer, SQL code (SELECT ...
     FROM with `*`, an aggregate or DISTINCT, or with plain columns at the start of a line or before WHERE, ORDER BY and
     the like; or WITH name AS). A bare Yes or No is never a problem, whatever the question (decision of 25.11.2026).
     With `answer_check_soft` (true) soft problems count too: more decimals in the main number of the answer (not a
     year, a number of the question, a total after "out of" or a conversion in brackets) than the largest rounding the
     Context, its conventions or the question ask for, in digits or words ("to two decimals", "2 d.p.", "to the nearest
     tenth", "as a whole number"), no sign where the question or Context asks for one, a share of a whole outside 0 to
     100 % (not a change of a share, not a share of a target or budget), a plain count that is negative or not whole,
     and a year of the question given alone as the number asked for. A count is free to be negative or not whole when
     the question asks for a change or a difference ("change", "difference", "differ", "differing"; "different" does not
     count) or for more, fewer or less, words read only in the question; and when the question or its Context gives a
     scale such as thousands or a unit such as FTE. An answer with a problem is sent back to the model with the exact
     reasons (prompt `answer_check.txt`), at most `answer_check_repairs` times (0 to 2, 1 by default), and only while a
     call is left outside `fallback_reserve_calls` and `fallback_reserve_tokens` (in the pack: while the question's
     budget has a call). An answer sent back only for soft problems is kept when its repair comes back with a hard
     problem or without a number, and on the SQL route also on every other exit without an answer (no usable reply, no
     turns left, a server error), never the pack. Still wrong after the repairs, a hard problem sends the SQL route to
     the pack and gives `unanswered_text` in the pack; a soft problem is kept. Numbers are only checked, never
     rewritten. A part of a multi-part answer is checked for an empty answer and SQL code only. The run log counts
     `answer_check_rejects` and `answer_check_repairs` (SQL route) and `pack_check_rejects` and `pack_check_repairs`
     (pack) when the check is on.
   - `sql_date_notes` (true) adds every full date of the question and its Context to the SQL prompt in exact form,
     for example `2026-12-08 = 20261208, Tuesday` (an ISO date may carry a time), and says when a weekday named with
     a date is not its own; at most `sql_date_notes_max_lines` dates (12), then a line with how many more.
   - `sql_source_ranking` (true) ranks the readable sources by what the question names, in `sql/sources.py`: an
     exact file name (original or stored), the words of a name weighted by their rarity among the sources, a
     publisher, and a format word (GTFS, NeTEx, IFC, CityGML, workbook or sheet, GeoPackage, GeoJSON, LAS, GeoTIFF,
     PDF, HTML); guides are never ranked. The best source with a signal is listed first and marked "named in the
     question"; the tables of the two best get their ranking score raised by `sql_source_rank_boost` (0.25, a
     quarter); while a source is named exactly, sources with no signal are listed by name only under "Other tables".
     No source is hidden: every table stays in `_manifest`.
   - `sql_gtfs_feed_by_date` (true; package E4, 29.11.2026; only with `sql_source_ranking`): when the sources hold at
     least two GTFS feeds and exactly one of them covers every date the question and its Context may mean (with a
     month name, in ISO, or day-first or month-first, both readings unless the Context states the order), that feed
     is listed first and marked, its tables raised, and the other feeds are listed by name only, in `sql/feeds.py`. A
     feed is a source with `calendar` or `calendar_dates` and at least one other GTFS table; a calendar file given as
     a source of its own is none. A feed's period runs from the first `start_date` to the last `end_date` of its
     `calendar` plus the dates its `calendar_dates` add (`exception_type` 1; a removed day covers nothing), read from
     its SQLite database; a feed with neither table, or with a date that is no date, is not counted. No date, no
     covering feed or more than one: the ranking above. False is the ranking of package A.
   - With all three false, the SQL route and the pack behave as before package A.
6. **Dates, failing SQL, arithmetic and give-ups (package B, 25.11.2026; no model involved):** each part has its own
   switch under `[answering]`, true by default; with all of them false the SQL route is that of package A.
   - `sql_date_iso_columns`: a text column whose every value is a date written day-first or month-first (one
     separator `/`, `.` or `-`, a 4-digit year, an optional time) in one unambiguous order (some first part above 12,
     or some second part above 12, never both) gets a column `<name>_iso` with `YYYY-MM-DD` (and the time), next to
     the original column, in `sql/store.py`. An ambiguous, mixed or damaged column gets none. The schema shows the
     column as `YYYY-MM-DD` and notes "compare dates through `<name>_iso` (YYYY-MM-DD)".
   - `question_values`: a line `Values in the question: ...` below the question in the SQL prompt, in
     `answering/question_values.py`: its dates in ISO (in the order their parts show, else the one order of the
     source's date columns, else the one the Context states, else both readings), its numbers with thousands
     separators or a decimal comma without them (a number that may be either, such as `2.862`, in the convention the
     Context states, else both readings), its quoted text as written, and `yes/no question` when it is one in its
     grammar (an auxiliary first, "whether", "дали"). No line when there is nothing to show.
   - `expected_answer_type`: a line `Expected answer: ...` below it (integer count, percentage with the decimals
     asked, decimal value with N decimals, date, yes/no with the values that support it and what a following request
     such as "Give the area" asks for, text/name or list), from the question's words; none when its shape is unknown.
     "Can you ..." requests and a month such as "May 2020" are no yes/no questions. A percentage is expected only when
     one is asked for ("what percentage/share/proportion of", "in percent", "as a percentage"); only a "how many"
     question goes before it, and "number of" never wins over an asked percentage. With `answer_check_soft`, a count that is not a whole number is `count_not_integer` ("number of" a measure
     is no count), and a percentage without any number but a year is the soft code `type_mismatch`. The yes/no line
     never rejects an answer; an answer to a yes/no question, or one that starts with Yes or No, is never a give-up.
   - `sql_auto_repair`: a failing query gets one repair without a model call, only when it is unambiguous: a
     source's file name used as a table becomes its one table (with several tables, the error lists them), Markdown
     fences or a stray trailing `}` are removed, the one closing parenthesis it misses is added at the end, or an
     unknown column becomes the one column of the queried tables at least `sql_auto_repair_column_similarity` (0.85)
     alike. The repaired query runs, and the model sees `NOTE (auto_repair): ...` with its result; when the repair
     fails too, the first error stays. The run log counts `sql_auto_repairs`.
     - `sql_auto_repair_wide_columns` (package E2): when no column is that alike, an unknown column with a year or
       quarter becomes the one column with exactly its years, quarters and other numbers (`Q1_2023`, `2023 quarter 1`
       and `c_2023_q1` are alike) and exactly its words in any order (`c`, `q` and `quarter` count as no words); a
       name of only digits is never replaced. Without one such column the
       error gets a `Hint:` with the exact names of at most `sql_auto_repair_wide_hint_max_columns` (10; 0 gives
       none) columns that have those years and quarters, or, when none has them, any year or quarter. A year or
       quarter is never guessed.
   - `sql_empty_diagnose` (package E1, 29.11.2026, an experiment for measuring): when one SELECT returns no row and
     its WHERE is only conditions joined by AND (no top-level OR, no subquery), each condition is tried alone over the
     same FROM, read only and within `sql_execute_max_vm_steps`. A condition `column = 'text'` (or `IN` with one
     value) on a TEXT column that matches no row gets the one stored value equal to it without case, outer or repeated
     spaces and Latin marks; the query with it runs, and when it returns rows the model sees
     `NOTE (empty_fix): ...` with them. The run log counts `sql_empty_fixes`. Otherwise the result names the
     conditions that alone match no row, with up to `sql_empty_diagnose_max_values` (5) closest stored values each.
     A column with more than `sql_empty_diagnose_max_distinct` (20000) distinct values gets no replacement, only
     the hint.
     The same holds for one row of only 0 or NULL from an aggregate without `GROUP BY` (`COUNT`, `SUM`, `AVG`, `MIN`,
     `MAX`): the fix is taken only when it gives a value other than 0 or NULL, the hint comes as
     `NOTE (empty_diagnose): ...`, and a count that is truly 0, with no condition empty alone, stays as it is.
     False keeps the stored-values hint alone.
   - `share_hundred_hint`: when the question asks for a share or percentage and a result of one row is exactly 100
     (or exactly 1 in a share, ratio or percent column), the result tells the model to put the condition only in the
     numerator, for example `SUM(CASE WHEN … THEN 1 ELSE 0 END) * 100.0 / COUNT(*)`.
   - `answer_check_number_from_sql` (with `answer_check_soft`): when SQL returned rows, a final answer whose main
     number is in no SQL result (as given, rounded to the decimals it shows, or a ratio times 100), in the question or
     its Context gets the soft code `number_not_from_sql`; the repair asks to compute the number in SQL and quote it.
   - `answer_check_gave_up_with_rows` (with `answer_check_soft`): when SQL returned rows, a final answer that gives up
     (one of `answer_check_give_up_phrases`, and no number of its own) gets the soft code `gave_up_with_rows`; the
     repair says how many rows SQL returned. An answer backed by verified document citations gets neither code.
   - `answer_check_question_types` (true; the owner's choice of 25.11.2026 to measure both): false makes the checks
     guessed from the question text hints only, on the SQL route and in the pack. `type_mismatch`, and
     `count_not_integer` from the question's "how many" or "number of" or the expected type, then never send an answer
     back; the `Expected answer` and `Values in the question` lines stay in the prompt. The checks of the data stay:
     an empty answer, SQL text, decimals against the Context, a share outside 0 to 100 %, a year given as the value,
     `number_not_from_sql` and `gave_up_with_rows`. True is the behaviour of package A for these checks.
   - The repairs of these checks go through `answer_check_repairs`: no new calls, within the 15 calls and 12,000
     generated tokens of a question. No prompt file changed, so the prompt hashes of a run stay as they were.
7. **Questions of two parts and shares of 100 % or 0 % (package B2, 27.11.2026; no model involved):** each part has
   its own switch under `[answering]`, true by default; with both false the SQL route and the pack are those of
   package B.
   - `expected_answer_parts` (with `expected_answer_type`): a question of more parts gets the type of every part in
     order: `Expected answer: integer count; percentage with 2 decimals`. A part starts only at a question word of
     `expected_answer_part_words` (whole words, in any case; by default "what", "which", "who", "whose", "when",
     "where", "how many", "how much", "by how much" and "to what extent") after "and", ";", a stop or a comma; after
     a bare comma never at "which", "who", "whose", "when" or "where", so that a relative clause stays in its part. A
     request ("Give the permit count", "Report the percentage", "State the number of its stops") never starts a part,
     nor by default does an auxiliary ("is", "does"), so a yes/no clause after the question ("How many parks are
     there, and is the number of trees above 1000?") stays in its part; an auxiliary added to the setting starts a
     part (decisions of 27.11.2026). A first piece of no known shape with no question word at all ("In Centar, how
     many parks are there and what share of them have benches?") is no part, and the parts after it stay; one with a
     question word anywhere inside ("In which district were the most permits issued, how many were there, and what
     share were approved?") keeps the type of the whole question (decisions of 27.11.2026). This holds for a relative
     "where", "when", "which" or "whose" as well: "For the parks where benches were installed, how many are there,
     and what share have lights?" gets `Expected answer: integer count`, the type of the whole question, as with
     `expected_answer_parts = false`. It is a known limit kept on purpose: the safe direction, never a false part
     (decision of 2026-11-27). A part of no known shape is left out, and a question of one part, a yes/no question
     included, keeps its line. Only the line changes: the checks
     (`type_mismatch`, `count_not_integer`) read the type of the whole question, as with
     `expected_answer_parts = false`, so they find the same with parts and without.
   - `answer_check_share_extreme` (with `answer_check_soft`, on the SQL route and in the pack): a question with one of
     `answer_check_share_words` (whole words, in any case) and none of `answer_check_share_unbounded_words` (a change,
     a target, a budget or the like; a word may end in -s, -es, -ed or -ing, and "point" alone is none), and no yes/no
     question, gets the soft code `share_whole_or_none` when every percentage of its answer ("%", "per cent",
     "percent", with a decimal point or a decimal comma such as "0,00 %"), but those the question or its Context
     gives, is exactly 100 % or 0 %. One percentage of any other value anywhere in the answer leaves it unmarked; the
     share word of the answer is not read (decision of 27.11.2026). So "100 % of the parks have benches" and "The
     share is 100 %; 100 % were surveyed" get the code, while "The share is 40 % and 100 % of the parks have trees"
     and "The share is 100 % compared with a target of 80 %" do not. An answer with no such percentage gets it when a
     bare 0, 0.0 or 1.0 (or 0,0 or 1,0) is the first number after a share word in the same sentence (a bare 1 is
     none). Its repair says that the condition may be in both the numerator and the denominator or the division
     integer, to keep the condition only in the numerator and multiply by 100.0, and to give the share again and say
     why if it really is 100 % or 0 %. The answer is only marked, never changed: a repair that gives 100 % again is
     the answer, and one without a number leaves the first answer. On the SQL route an answer of several parts (the
     multi-part answer of `sql_multipart`) gets no share check: its parts are checked only for an empty answer and
     SQL text, as in package A.
   - `sql_share_denominator_fix` (package E3, 29.11.2026, an experiment to measure; no model involved): when a share
     question (the words of `share_hundred_hint`) gets a one-row result of exactly 100 or 0 (or 1 in a share, ratio
     or percent column) from one SELECT over one table with a `WHERE` whose conditions are joined by AND (no OR, JOIN
     or comma, subquery, GROUP BY, HAVING, compound, CTE or window), the program counts the numerator and the
     denominator itself, read-only and without provenance, only in three exact forms (the narrowing approved on
     29.11.2026). In each, the share's select item is a count of rows (`COUNT(*)`, `COUNT(*) FILTER (WHERE …)`,
     `SUM(CASE WHEN … THEN 1 ELSE 0 END)` or `COUNT(CASE WHEN … THEN 1 END)`, times numbers, in `ROUND` or `CAST`)
     over a bare `COUNT(*)`, and every other item of the select list is a plain column reference (with its table,
     quoted or not) or a literal, with an optional alias; a function call of any name, quoted or not, a subquery,
     `CASE`, arithmetic or `OVER` beside the share give no fact (a closed list, reviews 3 and 4 of 29.11.2026):
     1. a numerator without a condition of its own and one condition in the `WHERE`: the denominator is the whole
        table;
     2. a numerator whose `CASE WHEN` or `FILTER` condition the `WHERE` holds (compared without case and blanks, or
        each of its conditions joined by AND): the denominator is the `WHERE` without those conditions, its frame
        ("the parks in Centar that have benches" counts the parks in Centar);
     3. an integer division (no decimal point, no `CAST`) that gives exactly 0, multiplied by 100 or by nothing (never
        a 100 inside the parentheses of the denominator): the model's own counts, the `WHERE` and the numerator's
        condition over the `WHERE`, in real arithmetic.

     Every other form gives no fact: a numerator condition that the `WHERE` does not hold (but form 3), a denominator
     with a `CASE` or `FILTER`, `AVG`, `SUM` of a column, `COUNT(DISTINCT …)`, `COUNT` of a column, a number as the
     denominator, or a value without an aggregate. When the denominator is larger, the result tells the model
     `NOTE (share_fix): numerator N of M rows; share = X %` (X with `answer_default_decimals` decimals), and the run
     log counts `sql_share_fixes`. The numbers count as SQL numbers for `number_not_from_sql`; the answer is the
     model's and is never changed. False: as before.
8. **Understanding the question (package D1, 25.11.2026, and D1-P subphases, 27.11.2026; phase 1 of the staged
   answer):** with `sql_understand = true` (false by default until it is measured) and `understand_mode` set to
   `"single"` (default) or `"subphases"`, the SQL route reads the question into a JSON of analytical roles and checks it
   before the SQL turns. With `sql_understand = false` or `understand_mode = "off"`, the route is that of packages B
   and B2 (items 6 and 7).
   - **Call 1 in `"single"` mode** (`answering/understanding.py`, prompts `understand_system.txt` and `understand.txt`):
     without thinking, with the date notes and the Context's conventions before it, in at most `understand_max_tokens`
     (600) generated tokens per call and `understand_max_attempts` (3, at most 3) calls. A reply cut at its limit, not
     done or not the JSON is asked again with the attempt and the code of its problem. The JSON has the parts of the
     answer in order (an op of the lexicon, the measure, the entity, the source and table as written, the filters with a
     column phrase, a value or a period, include or exclude and a comparator; a share's part and whole, a change's old
     and new, a yes/no comparison, `depends_on`), the answer type and the decimals. Every call counts in the
     question's 15 calls and 12,000 tokens, outside the fallback's reserve; when every attempt fails, or the budget
     has no room, the route goes on as without it.
   - **Subphases P1–P6 in `"subphases"` mode** (`answering/subphases_extract.py`, `subphases_parse.py`,
     `subphases_assemble.py`, `subphases_call.py`, prompts `understand_p{3,4,5}_system.txt` and
     `understand_p{3,4,5}.txt`): P1 and P2 run deterministically in code with 0 model calls and extract only surface
     literals (quoted strings, standalone numbers after masking filenames/dates/quotes, `[files]` extensions,
     non-overlapping `[decimals]` phrases `0..6`, sentence-initial `[yes_no]` auxiliaries minus `polite_requests`, and
     `[both_phrases]`), never interpreting temporal words, comparators or polarity. P3, P4 and P5 run 3 narrow
     non-thinking JSON-schema calls (ordered parts + answer type + decimals; batched ops, dependencies, operands and
     non-temporal filters; verbatim temporal conditions per part, keeping open phrases as written so they stay marked
     `period_unread` while closed periods are converted to ISO by `read_period`) within
     `understand_subphase_max_calls` (5), `understand_subphase_max_tokens` (1,200), `understand_subphase_retries` (1),
     `understand_p{3,4,5}_max_tokens` (220/380/240), `understand_p3_max_parts` (6), `understand_quote_max_chars` (80),
     `understand_sub_early_call_limit` (2), `understand_sub_max_tables` (4), `understand_sub_max_cols` (16),
     `understand_max_decimals` (6) and `understand_fallback` (`"monolithic_if_early"` | `"none"`). Transport retries
     inside `budgeted_chat` may exceed the `5 / 1,200` subphase ceiling by up to `transport_retries` calls, while
     `QuestionBudget` (`15 / 12,000`) always holds. With the default settings (`retries = 1`, `early_call_limit = 2`),
     `monolithic_if_early` can trigger only after P3 fails (`2 <= 2` calls), not after P4 fails (`>= 3 > 2` calls). If
     P5 fails after P3 and P4 succeed, P6 preserves P3+P4 and logs `p5_failed`; P6 keeps P3's `decimals` verbatim
     (marking `decimals_unmatched` when outside the literal decimals of the question/Context) and validates through
     unchanged `parse_understanding` and `correct_understanding`. `python -m genai_skopje.answering.subphases_eval_io`
     exports standalone Phase-1 JSONL diagnostics without a SQL session (no `SessionTable` tables or columns, so it
     does not measure P4/P5's live-session column grounding).
   - **The lexicon** (`answering/lexicon.toml`, or the file `understand_lexicon` names): the English phrases of the
     roles (file, sheet), ops (how many, total, average, share, change, highest, lowest), exclusion (excluding, other
     than, non-), comparators (at least, at most, more than, less than, between), the words of a period the model writes
     (in, during, for; the joining word of; calendar year; from ... to, between ... and; since, after, before, until, by
     and from ... onwards; the neutral words on and the, which may stand outside a period; the open_end words today,
     present, now, the present, to date and ongoing, each a whole side of a reading with no bound), the words after or
     before which an op phrase names no single op (by; speed, rate, density, per), the op phrase that may name several
     ops (how many: a count, a sum, a change or a share), the months, quarters, units and Latin Macedonian digraphs,
     the words that bind a phrase to a date or yes/no column, and the literal tables `[decimals]` (`0..6`), `[yes_no]`,
     `[both_phrases]` and `[files]`. A phrase has one meaning; a duplicate, a second meaning, an unknown name, a missing
     word of a period or an empty list of open_end words is refused.
   - **The program's checks** (`answering/periods.py`, `answering/correction.py`, no model): the program never replaces
     the model's period (decision of 26.11.2026, "Yes, only mark") and gives no note on a period of the question
     (decision of 26.11.2026, "remove them"): four reviews in a row found such notes claiming more than the program had
     read ("after the end of 2019", "in 2019 or later", "except in 2015", "the following year", "on or after"), so it
     reads no period of the question. It only puts the model's own dates in ISO (`period_iso`): a month with its year, a
     year or calendar year, a quarter, ranges of months, years and days with both ends included (also "July to September
     2026" and "June–August 2026"), and an exact day; a closed reading with an open comparator becomes the model's own
     bound date (`period_bound`). A text with more than one month, quarter, year or period ("June and August 2026",
     "March or April 2020", "in 2015 and 2017"; "and" without "between" is never a range) cannot be read surely: a
     value stays as the model wrote it, with no `value_period`. The program reads a text only when the whole of it is
     one period (decision of 26.11.2026, "1, whole text or nothing"): outside the period there may be only the neutral
     words, in, during or for, and punctuation. A text with any other word ("the first half of 2015", "end of 2019",
     "week 12 of 2020", "Park Zena Borec in 2019") stays exactly as the model wrote it: no `value_period`, `period_iso`
     or `period_bound`, and a period is only marked `period_unread`. An open text of the model, one period with one
     open word right before it (since, after, before, until, by, or from with onwards after the period: "before 2015",
     "since 1 February 2008", "from 2015 onwards", "until between 2015 and 2019"), is never read, whatever the
     comparator (decision of 27.11.2026; review 11 of D1): whether its word takes its own end in is not sure ("after
     2015" with >= would let 2015 in, "since 2015" with > would leave it out, "until" and "by" may go either way), so
     it stays exactly as written, as a value or in a reading, with no `period_iso`, `period_bound`, `value_period` or
     `date_iso`, and is only marked `period_unread`. A text is open when it is one open word, or from with onwards,
     around a rest the program reads as one period, a date in numbers included ("since 13/2/2008"); a rest it cannot
     read surely ("since 1/7/2007") makes no open text, and the text stays as written (review 12 of D1). A reading with
     an open comparator becomes its bound date only when every side the model wrote is one period the program reads; an
     empty side, or one that is as a whole a word of the closed list `open_end` of the lexicon ("today", "present",
     "now", "the present", "to date", "ongoing"; decision of 27.11.2026), names no bound there: "2020-01-01" to "today"
     with >= is >= 2020-01-01. A side that is open, cannot be read or is any other text ("the first half of 2019",
     "until today", "the end of time") keeps the whole reading as written, marked `period_unread`, and so does a
     reading whose two read sides run backwards ("2019" to "2015"; review 13 of D1). Nothing of the model's text is
     dropped, except that a bound by design keeps only the side its comparator takes ("2015" to "2019" with >= is
     >= 2015-01-01). A word of `open_end` as a value, outside a reading, stays as written. A reading that
     cannot be read, closed or open, stays as written and is only marked `period_unread` in the run log; the model
     never sees it. A fiscal, financial, school, academic or budget year has a word outside its period, so it is not
     read, and a year written 2019/20, 2019-20 or 2019-2020 is no calendar year.
     The date notes before call 1 give the full dates of the question and its Context as written, and read no period. A
     day the model gives as a value ("13 February 2008", "2/13/2008") goes to ISO; one that cannot be read surely
     ("1/7/2007") stays as written. Dates go to ISO, a value that is one number loses its thousands separators ("2.862",
     "2,500", "100,200,300" and "070.123.456" stay), units take the data's spelling, and a part computed from others
     gets them in `depends_on`. The program never changes the model's op or include and exclude either: a mismatch with
     the question is marked (`op_mismatch`, `polarity_mismatch`) and the block notes "the question says: ..."; an op
     phrase counts only where it names one single op, never right after "by" ("by how many ... exceed") or before a
     ratio word in its clause ("average speed", "benches per park"); "how many" never marks an op, and a part that is a
     count, a sum, a change or a share is never marked next to it.
   - **Binding** (`sql/binding.py`), after the table choice: each value is first looked for exactly over the whole
     column (in any ASCII case, as a parameter, within `sql_link_max_vm_steps`), with the sampled values that are the
     same text in the other script ('Centar' and 'Центар' are both offered); then among the sampled distinct values of
     the tables of the sources ranked first (its own column first). Values are folded the same way on both sides:
     case and Latin accents, and, only when the two sides are in different scripts, Latin and Cyrillic as in
     `sql/linking.py` with the Latin Macedonian digraphs of the lexicon ("Chair", "Shuto Orizari", "Gjorche Petrov"
     and "Karposh" meet 'Чаир', 'Шуто Оризари', 'Ѓорче Петров' and 'Карпош'); Latin meets Latin and Cyrillic meets
     Cyrillic as written ("sell" never meets 'Shell', "Шара" never 'Сара'). The same
     text or the same word stems ("damaged" is 'Damage') is bound, several are offered; a subset or a prefix ("park"
     and 'Parking') is only offered as "closest, check". A value and a data value of the other polarity
     ("non-residential" and 'Residential', either way) never match; with nothing else the binding is
     `polarity_mismatch` and the block notes the data's value. None found is "no such value" only when every search
     was complete, else "not among the sampled values". A column phrase is the column named with its words in any
     order (`confirmed_date`, `date_confirmed`), else a yes/no column that must be true with a date column
     (`confirmed` and `report_date`); both are offered with sample values when both exist. A period goes through a
     date's ISO column.
   - **The SQL turns** get an `Understanding of the question` block below the question: the parts in the order of
     the answer with their dependencies, each condition in exact form with the bound columns and values (or what
     stays doubtful), and the answer type. The `Expected answer` line of packages B and B2 always stays, with the
     type of every part and what a yes/no asks for, so when it is there the block leaves out its `Answer type`
     line and the turns hold one line of the answer type (decision of 29.11.2026). No reading, no block.
   - The run log counts `understand_calls`, `understand_tokens`, `understand_ok`, `understand_failures`,
     `understand_marks` and `understand_bindings` when the phase runs (plus `understand_mode`, `understand_ms` and
     `understand_stages` in `"subphases"` mode); the run line hashes only the active understanding prompts
     (`understand*` in `"single"`, `understand_p{3,4,5}*` in `"subphases"`, plus `understand*` unless
     `understand_fallback = "none"`) and the lexicon (`understand_lexicon`) only when the phase can run.
9. **Data shape, spatial SQLite functions and GTFS indexes (package C, 25.11.2026; no model involved):**
   - `sql_long_tables` (true) detects tables where years or periods (`1900`–`2100`, `YYYY-YY`, `YYYY/YY`, `YYYY Q1`–`Q4`;
     `sql_long_year_min_ratio`, `sql_long_year_min_distinct`) or measure/quantity names (`<= sql_long_max_keys` distinct
     values, 16 by default, up to 64; `sql_long_max_eav_cols`, `sql_long_max_ent_cands`, `sql_long_eav_min_ratio`,
     `sql_long_eav_min_distinct`, `sql_long_eav_min_avg_keys`, `sql_long_eav_min_grid_fill`,
     `sql_long_eav_min_repeat_share`) are stored as rows rather than columns, in `sql/shape.py`. It adds a `Note:` with
     sample key values and query guidance (`WHERE col = ...` or conditional aggregation / self-join) and, when
     `sql_long_table_views` is true and the table is lossless and within `sql_long_view_max_rows` rows (2000 by default)
     and `sql_long_max_wide_cols` columns (48 by default), creates an automatic `{table}_wide` `TEMP VIEW` with one safe
     identifier column per key value while preserving `SQLITE_READ` provenance on the underlying base table. Every wide
     view carries its explicit `column = 'original_key'` map across all scripts and symbols in the schema note and
     `Helper views:` (decision of 26.11.2026); when that map does not fit `sql_schema_max_tokens`, no wide view is
     created.
   - `sql_spatial_functions` (true) materializes OGC EWKT/WKT geometry text (`geom`, or `geom_wkt` on name clash) for
     GeoJSON, GeoPackage and GML layers and registers deterministic pure-stdlib `ST_*` functions on the SQLite session
     connection (`ST_Distance`, `ST_DWithin`, `ST_Contains`, `ST_Within`, `ST_PointInPolygon`, `ST_Intersects`,
     `ST_Area`, `ST_Length`, `ST_Perimeter`, `ST_Point`, `ST_MakePoint`, `ST_Centroid`, `ST_X`, `ST_Y`,
     `ST_GeometryType`, `ST_GeomFromText`, `ST_GeomFromGeoJSON`, `ST_SetSRID`) in `sql/spatial.py` (zero new packages),
     projecting geographic coordinates via BNG or UTM where applicable (or Haversine / authalic WGS84, with
     `sql_spatial_geodesic_fine_pairs` bounding 3-point geodesic arc sampling). Geometries serialize at full float
     precision as `SRID=<code>;WKT` or `CRS=<encoded>;WKT` for non-EPSG/context CRSs. Both the `SRID=0;` prefix and
     CRS argument `0` mean no SRID (bare geometry). Unknown SRID/CRS values are preserved by constructors/accessors
     and compared planarly when both sides share the same canonical CRS (code and unit), returning `NULL` only when
     segment/vertex operations (`n1 * n2`) exceed `sql_spatial_max_seg_ops` (100,000 by default), an unsupported
     projection is required, or a metric unit is unknown. One memoized CRS resolver governs all `ST_*` operations
     (decisions of 26.11.2026 and 27.11.2026), deciding same-CRS alignment solely by canonical CRS (code and unit)
     with unit precedence: a geometry CRS's own explicit WKT/PROJ unit always wins; for a bare unitless code
     (`EPSG:<code>`, `SRID=<code>`, integer SRID), an explicit context `default_crs` unit compatible with `kind`
     overrides EPSG's default (context claiming a unit or WKT kind contrary to `kind` is rejected with a recorded mark
     in `context_crs_rejects` and falls back to the table); otherwise the single verified CRS list in
     `sql/epsg_crs.toml` (validated eagerly on load and shared across `sql/geometry.py`, `sql/spatial.py`,
     `readers/tiff.py`, `readers/gml.py`, and `tools/geometry.py`) supplies EPSG's unit definition (leaving unit
     `unknown` for codes not in the verified list). Bare point coordinates share one CRS
     rule across `ST_Point`, `ST_PointInPolygon` (defined identically to `ST_Contains(g, ST_Point(x, y[, crs]))`),
     and all topological/metric `ST_*` predicates: context `default_crs`
     applies when its coordinate regime matches (projected context CRS applies only outside lon/lat bounds), bare
     lon/lat default to `EPSG:4326` unless a geographic context CRS overrides, bare non-lon/lat points against a
     CRS-tagged geometry return `NULL` without matching context CRS, and two CRS-less geometries compare directly when
     their ranges match (`sql_spatial_bare_proj_min_coord` rejects bare lon/lat against projected metres). Parsed/projected geometries and
     sweep indexes live in a session-scoped `SpatialCache` bounded by `sql_spatial_cache_max_vertices` (200,000 by
     default) and cleared when `SqlSession` closes; when spatial or coordinate-pair columns exist, the schema lists the
     available `ST_*` functions.
   - `sql_gtfs_indexes` (true) creates unconditional non-partial B-tree indexes on GTFS join keys (`trip_id`, `stop_id`,
     `service_id`, `route_id`, plus composite `(trip_id, stop_sequence)` and `(service_id, date)` when present, omitting
     a redundant single-column `trip_id` index when `(trip_id, stop_sequence)` exists) without running `ANALYZE` (so
     `sqlite_stat1` never inverts join order against the recursive `gtfs_active_services` view) and omits redundant
     casts in `gtfs_trips` when column types match, keeping `trips`, `gtfs_trips`, and `gtfs_trip_stops` joins fast.
   - With these switches false, materialization, schema rendering and SQL execution behave identically to before
     package C.
10. **Deterministic data-shape notes and structured facts (package D3, decisions of 26.11.2026 and 27.11.2026; no model
   involved):**
   - `sql_shape_notes` (false by default) inspects up to `sql_shape_notes_max_tables` (6 by default) active tables in
     `sql/shape_notes.py` (with lexicon data in `sql/shape_lexicon.toml`), ordered from smallest `row_count` to largest
     with per-table query and VM-step shares (carrying unused budget forward), bounded by
     `sql_shape_notes_vm_steps` (100,000,000 VM steps per query), `sql_shape_notes_total_vm_steps` (250,000,000
     cumulative VM steps per question), and `sql_shape_notes_max_queries` (64 queries per
     question; thresholds `sql_shape_notes_probe_rows`, `sql_shape_notes_total_max_group_rows`,
     `sql_shape_notes_total_col_min_share`, `sql_shape_notes_text_num_min_share`,
     `sql_shape_notes_text_clean_min_share`, `sql_shape_notes_active_null_min_share`,
     `sql_shape_notes_m2o_max_distinct_share`). It appends a concise factual `Data shape:` block to the SQL prompt
     within `sql_shape_notes_max_chars` (1400), `sql_shape_notes_max_lines` (16), `sql_shape_notes_max_tokens` (400)
     and the remaining `num_ctx` room before document passages, records `shape_notes_enabled` and `shape_notes_tokens`
     in `run.jsonl`, and exposes `ShapeNotesResult.to_dict()` for deterministic SQL construction in package D4.
   - Covers full-table SQL-verified (`verified = true`) bare facts without interpretive directives: row grain
     (`unique_key_cols`) and `many-to-1` parent keys (`COUNT(DISTINCT ...)`), sub-tables in `_block` (including exact
     equal-sum `_block` pairs and verified `_block` units), arithmetically verified flat and hierarchical summary rows
     and columns (`sql_shape_notes_total_tol = 0.01`), full-table numeric boundary values and text/companion `markers`
     counts, stem-paired nullable end-date counts (`0 < null_count < row_count` with full-timestamp `end >= start`),
     exact-`GLOB` full-table date/time shape counts (`<col>_iso` and `<col>_sec` companions, split `year/month/day`,
     setting `lexical_order_safe` only when fixed width and trimmed raw storage hold across all non-empty values),
     verified numeric `[min, max]` scales (with exact `0..1` proof reason), vocabulary-verified per-row units, spatial
     units, explicit CRS and complete `[-180,180]×[-90,90]` bbox bounds, annotated wide year columns and gaps (using
     declared column/table units without prefix guessing), trimmed full-table code domains
     (`sql_shape_notes_max_code_values = 12`, including 1-to-1 `code = label` pairs and exact distinct counts above the
     cap), and SQL-verified GTFS `gtfs_active_services` / `gtfs_trips` facts (including `direction_id` saturation).
   - With `sql_shape_notes = false`, `build_shape_notes` is not called and prompt construction and hashes stay
     identical to before package D3.
11. **Deterministic SQL plan compilation and execution (package D4, decision of 27.11.2026; zero model calls during SQL
    compilation and execution):**
    - `sql_plan_execute` (false by default; requires `sql_understand = true` with `agent` and `sql_agent` on; paired
      with `sql_plan_answer_only = true` and `sql_plan_max_parts = 6`, `1` to `16`) compiles and executes read-only
      SQLite SQL deterministically in `sql/plan_sql.py` solely from the D1 `Understanding` + `Binding` (`36f7e03`) and
      the verified (`verified = true`) structured facts of `ShapeNotesResult` (with zero wide-year, long-table or unit
      guessing and zero regexes over question text; reusing the D3 result when `sql_shape_notes = true` and computing
      verified shape facts internally when `sql_shape_notes = false` without altering the prompt or
      `shape_notes_tokens`).
    - Covers `COUNT` (`COUNT(*)` and `COUNT(DISTINCT)` via verified `many_to_one_keys`, plus non-correlated GTFS
      `gtfs_active_services` subqueries), `VALUE`, `SUM`, `AVG`, `SHARE`, `CHANGE` (verified wide years, linked long
      tables, and multi-part CTEs), `MIN`/`MAX` (scalar and winner entity with `LIMIT 2` tie detection), `COMPARE`
      (`Yes`/`No` with both supporting values and difference), and independent multi-part `PAIR` queries, computing
      shares, changes and unit conversions in full-precision Python floats and recording Auto-Provenance via
      `SqlSession`.
    - Fails closed to the multi-turn SQL agent with full provenance rollback whenever any plan mark (`period_unread`,
      `op_mismatch`, `polarity_mismatch`, `depends_added`, `decimals_unmatched`), non-empty `Part.notes`, `LIST`,
      standalone document passages, ambiguous/unverified binding or D3 shape fact, undocumented numeric sentinel or
      companion `markers` (`[z]`/`[c]`/`[x]`), `0` or multiple rows on scalar lookups, tied extremum, `NULL`, or
      division by zero occurs (spending zero extra model calls when compilation or SQL execution rejects); when
      `sql_plan_answer_only = true` and D4 SQL succeeds, one non-thinking `answer_only` call writes the sentence and,
      if it abstains (`gave_up_with_rows`) or fails `answer_check` / `number_not_from_sql`, rolls back provenance and
      falls back to the SQL loop within the remaining call and token budget.
    - Logs `d4_evaluated`, `d4_executed`, `d4_fallback`, `d4_answer_type`, and `d4_fallback_reason` in `run.jsonl` only
      when `sql_plan_execute = true` (summarized via `summarize_d4_run_log`); with `sql_plan_execute = false`, zero D4
      calls run and every request body, prediction, and `run.jsonl` counter stays identical to the base.
    - With `trace = true` (a Train or dev run), each line of `trace.jsonl` also holds the reading of D1
      (`understanding`, `understand_marks`) and D4's outcome (`d4`: `used_d4`, `fallback_reason` and `detail`, the
      parts and, per reason, the filters with an unread period, the filters whose binding is not one bound column
      with the columns and values compared, or the named source and table with the tables of the question).
    - A source the reading names links by the source's alias, source id, file name with or without its extension,
      title or table, as a whole or by all its words; one that links to none links to the one table of the question
      (the one its bound filters point to, or the one holding its measure, its entity's grain for a count), and with
      more than one candidate D4 goes back to the agent (`unknown_source`).

With `[answering] agent = true` and `sql_agent = false`, the legacy DSL agent (`answering/agent.py`,
`select_*`/`plan_*`/`answer_*` settings) remains available. Every agent call is sent only while it leaves
`fallback_reserve_calls` calls and `fallback_reserve_tokens` tokens; whenever the agent stops without a usable answer,
the question falls back to the pack within the same budget. The settings hash and the run log count only the active
route's prompts (`sql_system`/`sql_turn` when `sql_agent = true`, or `agent_system`/`select`/`plan`/`revise` when
`sql_agent = false`). With `trace = true` a Train or dev run writes `trace.jsonl` next to the run log; a Test run
with `trace = true` is refused.

`dev/tools/remote_job.py` runs a job on a cloud GPU session. Its settings are under `[remote]` in
`config.local.toml`: the cloud CLI, the SSH key, the GPU order, the poll interval, the minimum balance, the server
archive's URL and SHA256, its binary and environment, the folder on the machine, the sources archive and the upload
chunk size are required. The guard's settings have defaults, and so do `ssh_busy_attempts` and
`ssh_busy_wait_seconds`, which are not the guard's (below; see `dev/tools/remote_job.py`).

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe dev\tools\remote_job.py prepare --set dev --dev-file dev\dev.csv --runner genai_skopje.answering.remote
.\.venv\Scripts\python.exe dev\tools\remote_job.py run --job runs\<job> --max-units 5 --hours 2
```

- `prepare` builds `runs/<job>/` (outside git) from the committed code (`git archive HEAD`; uncommitted changes are
  refused), the set's CSVs, `job.json` and the SHA256 of every input. `job.json` carries the local `[answering]`,
  `[packing]`, `[retrieval]` and `[readers]` settings (never `[paths]` or `[remote]`), so the machine answers with
  the same settings, and `[tools]` too; `--runner genai_skopje.answering.remote` answers the questions there. A Test
  job with `[answering] trace = true` is refused. The organisers' sources archive is sent from the data folder:
  sending sources to a cloud machine needs the project owner's approval for each run.
- `run` starts only when the balance covers the minimum plus `--max-units`. After unpacking the code the machine
  installs `requirements.txt` with `pip install --require-hashes --no-deps`; when that fails, no step runs. It stops
  at `--hours`, when the units are spent or the balance falls under the minimum, fetches the results with their
  SHA256, and always stops the session and checks that the session list is empty. Exit codes: 0 done, 1 a step
  failed or a session may still run, 2 nothing was started.
- When the machine's SSH connections are all in use (the CLI's HTTP 429 on an ssh call), the call is made again up
  to `ssh_busy_attempts` times in all (default 6), `ssh_busy_wait_seconds` apart (default 5), never past the call's
  deadline (the hard deadline for polls).
- Before the session exists, `run` starts an independent guard (`dev/tools/remote_guard.py`) outside its own process
  tree and with no window. The guard stops the session when the main tool dies, hangs past the hard deadline
  (`--hours` plus `cleanup_minutes`) or the balance falls under the minimum; the main tool stops the session when the
  guard is gone. On Windows a one-time Task Scheduler task also stops the session at the hard deadline. Without a
  stored password it runs only while the user is logged on; it deletes itself after `task_expire_hours`.
- After every run, check by hand that the cloud CLI's session list is empty.

Python 3.12 or later is needed on the cloud machine too (`python3`). The test of a real scheduled task is skipped
unless `GENAI_SKOPJE_REAL_SCHTASKS=1` is set; it registers a task a minute ahead and deletes it.

## Challenge rules

- One generative model of at most 3 billion parameters, at most 15 calls and 12,000 generated tokens per question.
  `genai_skopje.budget` counts every call, retries included, before it is sent; `genai_skopje.model` refuses a
  model over 3 billion parameters. None of these limits can be raised in `config.local.toml`.
- Test questions and Test sources are used for inference only; nothing is trained or tuned on them, and no answer or
  rule is written for a specific Test question.
- The OCR is not a generative model and makes no model call; an image description is a call of the run's own model
  and counts against the same limits.
- Dependencies use permissive, non-copyleft licences only (Apache 2.0, MIT, BSD). Some wheels bundle components
  under other licences, unmodified (numpy: the GCC runtime, GPL-3.0-or-later with the
  GCC Runtime Library Exception; pypdfium2: data files under CC-BY-4.0); `requirements.txt` lists them per package.

## Third-party models

The OCR models are not in this repository; `ocr_models_dir` points at them and `ocr_models_sha256` pins them.

| File | What | Source and licence |
|---|---|---|
| `doc_ori.onnx` | Page orientation (PP-LCNet_x1_0_doc_ori) | PaddleOCR, Apache-2.0 |
| `det_server.onnx` or `det_mobile.onnx` | Text detection (PP-OCRv5 DB) | PaddleOCR, Apache-2.0 |
| `textline_ori.onnx` | Text line orientation (PP-LCNet_x1_0_textline_ori) | PaddleOCR, Apache-2.0 |
| `mixL.onnx` with `mixL.yml` | Recognition of Macedonian Cyrillic and Latin text | Fine-tuned from `mjurukov/macedonian-ocr-v8` by Martin Jurukov (CC-BY-4.0) and PaddleOCR (Apache-2.0) |

## Licence

Apache License 2.0. See [`LICENSE`](LICENSE).
