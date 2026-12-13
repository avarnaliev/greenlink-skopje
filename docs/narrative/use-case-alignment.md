# Use Case Alignment

*(Portal Criterion: Use Case Alignment — 20 points)*

This proposal addresses the **GenAI for Good Challenge: Cities Edition** (IEEE Humanitarian Technologies and UNDP), **Skopje track**, aiming to build an AI helper that links building permits and urban plans with the City of Skopje's Green Cadastre.

## Alignment Between System Components and Skopje Municipal Workflows

The components implemented in the repository—together with planned permissive-licensed reader extensions—target data structures relevant to permit, urban-plan, and Green Cadastre review:

- **Tables and Workbooks:** Workbook and delimited-table readers extract both stored numeric values and formatted displayed strings alongside sheet rows and notes, exposing raw and formatted figures to the model.
- **Spatial Layers and Geometry:** GeoJSON and CityJSON readers extract feature properties and JSON Pointers; `genai_skopje.geo` currently implements planar polygon area and WGS84-to-British-National-Grid transformation only, so supporting Skopje's coordinate reference system is planned new code (`[TODO: owner — confirm target coordinate system for Skopje spatial layers]`), alongside planned readers for formats noted in `README.md` (`SQLite/GeoPackage`, XML documents, rasters, point clouds, and IFC).
- **Guides and Text Documents:** Dedicated guide-packing rules (`guide_max_tokens = 1,000`) keep explanatory documents visible beside retrieved records, while planned HTML and PDF readers (plus non-generative OCR if approved and implemented) address document sources (`[TODO: owner — confirm exact Skopje permit/plan document formats and whether OCR is needed]`).

## Data Governance Alignment

The City of Skopje's public GIS portal is treated strictly as **read-only** and used **only for prototyping**, because its licence is not published. All challenge data sources retain their original publisher attribution and licences in `SourceManifest.csv`.

## Missing Owner Inputs

- `[TODO: owner — Summary of consultations or letters of support with City of Skopje departments or municipal agencies]`
- `[TODO: owner — Specific Skopje municipal district, urban plan layer, or permit workflow planned for prototyping]`
- `[TODO: owner — Formal data-access and licensing pathway for City of Skopje GIS portal datasets beyond read-only prototyping]`
