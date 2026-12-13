# Impact Potential

*(Portal Criterion: Impact Potential — 25 points)*

`GenAI-Skopje` aims to support traceable municipal urban-planning and green-infrastructure review while staying practical for public-sector infrastructure.

## Traceable Citations in Permit and Plan Reviews

When readable sources are cited, deterministic code formats the model's labels into `SOURCE_ID | original file, locator | supported claim` lines pointing to specific spreadsheet cells, table rows, document sections, or JSON Pointers, allowing municipal officers to check the cited place directly rather than relying on ungrounded summaries. When none of a question's non-guide sources can be read and guides do not answer it, explicit abstention (`no_source_text`, with no evidence lines) avoids fabricated citations.

## Small-Model Compute Footprint

Using a single 1.7-billion-parameter open-weight model (`Q8_0`, Apache License 2.0) served on the same machine as the application, the system is designed to run on any machine with a suitable GPU; not yet run on our own hardware, it avoids per-query commercial API fees, and our `600`-question Phase 1 Test run executed on one rented cloud GPU for about an hour (`~1.7` GPU compute units) with explicit owner approval per run.

## Open Reproducibility Beyond Skopje

Because the runtime requires only Python 3.12's standard library and is published under Apache License 2.0 with permissive-only dependencies, municipalities can inspect, audit, and run the codebase without proprietary vendor lock-in.

## Missing Owner Inputs

- `[TODO: owner — Quantified impact KPIs: expected reduction in permit cross-check time or review backlog]`
- `[TODO: owner — Estimated number of City of Skopje officers, planners, inspectors, or citizens benefitting annually]`
- `[TODO: owner — Target environmental outcomes (e.g., green-parcel conflict detection, urban tree-canopy protection metrics)]`
- `[TODO: owner — Planned operational hosting, maintenance, and municipal handover sustainability model]`
