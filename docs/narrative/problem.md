# Problem Statement

Urban development decisions in the City of Skopje depend on connecting building permits and urban plans with the City of Skopje's Green Cadastre. Municipal reviewers, urban planners, and environmental specialists must verify whether proposed construction footprints, parcel boundaries, or infrastructure works conflict with protected trees, green parcels, or public green infrastructure.

In municipal planning workflows generally, urban plans, permit records, and green-infrastructure inventories are often maintained across separate tabular, text, and GIS files rather than one unified system, requiring manual cross-checking across identifiers, units, coordinate systems, and notes. The exact datasets, file formats, and schemas used by the City of Skopje are pending owner confirmation (`[TODO: owner — list the actual City of Skopje building-permit, urban-plan, and Green Cadastre datasets and formats]`).

Generic generative AI tools and ungrounded cloud assistants do not solve this problem for municipal operations:

- **Unverified claims and hallucinations:** Standard language models frequently fabricate numbers, drop units, misread workbook rounding or footnote markers, and omit traceable citations back to the authoritative document.
- **No structured spatial or tabular verification:** Off-the-shelf chat interfaces struggle to reconcile keys across multiple files, resolve cell-level spreadsheet footnotes, or compute projected planar polygon areas deterministically.
- **Data governance and licensing constraints:** The City of Skopje's public GIS portal does not publish an open-data licence and is currently usable only read-only for prototyping, while `[TODO: owner — confirm legal, privacy, and cloud-processing rules governing City of Skopje permit and planning documents]`.

Skopje therefore needs a compact, auditable AI helper—designed to run on any machine with a suitable GPU; not yet run on our own hardware—that links building permits and urban plans with the Green Cadastre and cites source locations for its answers.

## Missing Owner Inputs

- `[TODO: owner — Actual City of Skopje permit, urban-plan, and Green Cadastre datasets, formats, and legal/cloud-processing constraints]`
- `[TODO: owner — Annual volume of building permits and urban plans reviewed in the City of Skopje]`
- `[TODO: owner — Current scope and record counts of the City of Skopje's Green Cadastre (trees, green parcels, municipal districts)]`
- `[TODO: owner — Baseline staff hours or turnaround time required for manual cross-checking across permits, plans, and the Green Cadastre]`
- `[TODO: owner — Specific municipal regulations, bylaws, or urban-planning statutes governing tree and green-space protection in Skopje]`
