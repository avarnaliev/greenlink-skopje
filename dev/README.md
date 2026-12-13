# Development question set

Our own questions for measuring the system locally, next to the 9 Train examples. They are written by us and built
from the challenge's **Train sources only**; no Test question or Test source is read, copied or used here.

## Files

| File | What it is |
|---|---|
| `questions.toml` | The spec: settings, the value mode of each case, and the questions with their recipe and answer template |
| `tools/devset.py` | `build` writes `dev.csv` and `holdout.csv`; `check` re-checks them |
| `tools/recipes.py` | The recipes that compute each answer from the sources and record the locators they read as evidence |
| `dev.csv`, `holdout.csv` | Built files with the columns of `Train.csv`. Never edit them by hand: `check` rebuilds and compares |

`dev.csv` is for tuning. `holdout.csv` is looked at only when deciding whether a version is good enough to submit.

## The question set

47 questions, 32 in `dev.csv` and 15 in `holdout.csv`, over the three Train cases:

| Case | Values | Questions (tune / holdout) | Answer kinds |
|---|---|---|---|
| Helsinki region energy (`.xlsx`) | stored | 15 (10 / 5) | difference, percent change, share, percentage points, largest, per unit |
| England buses (`.ods`, `.html`) | displayed | 16 (11 / 5) | ratio to a base year, percentage points, per unit, markers and notes, largest, current vs constant prices |
| Liverpool tree preservation (`.csv`, `.geojson`, `.gpkg`) | — | 16 (11 / 5) | polygon area, dates, key sets across files, missing records |

13 questions are yes/no (6 yes, 7 no). Every answer was recomputed from the raw sources in two review rounds
(15.11.2026). `min_kinds` is 4: the Liverpool case has four recipe kinds today. Not covered yet: a "not supported by
the data" trap for the workbook cases, and a check of the hand-typed words in answers ("Yes", "No", marker meanings).

## Commands

From the repository root, with the challenge data configured as in the main README:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe dev\tools\devset.py build            # writes dev/dev.csv and dev/holdout.csv
.\.venv\Scripts\python.exe dev\tools\devset.py check            # exit 0 fine, 1 problems listed, 2 spec or data error
.\.venv\Scripts\python.exe dev\tools\devset.py check --show     # also prints each question with its raw values
.\.venv\Scripts\python.exe -m genai_skopje score-dev predictions.json --dev dev\dev.csv --dev dev\holdout.csv
```

`--spec FILE` and `--out FOLDER` point the tool at another spec or output folder.

## What `check` guarantees

- Every question names Train sources of its own Train case only, and has an answer and evidence.
- Every evidence locator exists in its source: the cell, row, note, column or record.
- No question copies Train: its question, context and answer must stay below the similarity threshold set in the spec,
  and its evidence must not be the same as a Train example's evidence.
- The built files are exactly what the spec and the sources give today.
- Each case covers at least the minimum number of answer kinds set in the spec.

## Sources and licences

The numbers and records in `dev.csv` and `holdout.csv` are derived from these Train sources of the challenge. Each
keeps its own licence, as recorded in the challenge's `SourceManifest.csv`.

| Source ID | File | Publisher | Licence |
|---|---|---|---|
| `SRC_d0ba40e73d2c` | `Paakaupunkiseudun_energiankulutus_1990_ja_2000-2024.xlsx` | HSY / Helsinki Region Infoshare | CC BY 4.0 |
| `SRC_f9068c4ee468` | `bus01.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_a40a7b1f7c87` | `bus02_km.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_04ef0398ed5b` | `bus02_mi.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_275feba90619` | `bus03.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_86c284e57780` | `bus04i.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_8512b6d57ce4` | `bus04ii.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_91e9cd9bb89c` | `bus05i.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_fa15375ecabf` | `bus05ii.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_d789f5d75489` | `bus06.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_097c5e7c4039` | `bus08.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_9c13649b37cc` | `bus08_policy.ods` | UK Department for Transport | OGL 3.0 |
| `SRC_442ef635e9b5` | `dft-bus-quality.html` | UK Department for Transport | OGL 3.0 |
| `SRC_7bc924533043` | `tpo-groups.csv` | Liverpool City Council | OGL 3.0 |
| `SRC_013eda19f72a` | `tpo-trees.csv` | Liverpool City Council | OGL 3.0 |
| `SRC_0e8ca062c66a` | `trees-2026-06-23.geojson` | Liverpool City Council | OGL 3.0 |
| `SRC_5b6ce878f23c` | `trees-dataset-2026-06-23.csv` | Liverpool City Council | OGL 3.0 |
| `SRC_5ddbc42bcd4a` | `trees.gpkg` | Liverpool City Council | OGL 3.0 |
| `SRC_4b81bb5b1c48` | `zones-2026-06-23.geojson` | Liverpool City Council | OGL 3.0 |
| `SRC_0e67edbba552` | `SourceGuide.txt` | Challenge organisers | CC BY 4.0 for organiser-authored wording |
| `SRC_d416160a72ba` | `SourceGuide.txt` | Challenge organisers | CC BY 4.0 for organiser-authored wording |
| `SRC_d8e99441762f` | `SourceGuide.txt` | Challenge organisers | CC BY 4.0 for organiser-authored wording |

Contains public sector information licensed under the Open Government Licence v3.0. The Helsinki region energy data
is published by HSY / Helsinki Region Infoshare under CC BY 4.0.
