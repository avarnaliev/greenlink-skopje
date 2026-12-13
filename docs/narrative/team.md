# Team Capability

*(Portal Criterion: Team Capability — 20 points)*

In accordance with the challenge rule prohibiting personal data and brand names in the entry, team composition and responsibilities will be stated by role without personal or brand names once supplied by the project owner.

Engineering discipline already demonstrated in the `GenAI-Skopje` repository includes:

- **Zero-dependency, tested codebase:** Python 3.12 implementation under Apache License 2.0 with no runtime third-party dependencies and an automated test suite enforcing at least `99%` branch coverage (`pyproject.toml`).
- **Leak-free local evaluation:** A `47`-question Train-only benchmark (`32` tuning questions in `dev/dev.csv` and `15` holdout questions in `dev/holdout.csv`) next to the `9` Train examples, with every reference answer recomputed from raw sources across two review rounds (`15.11.2026`).
- **Enforced runtime and submission checks:** Automated guards for pinned model identity, parameter/call/token budgets (`<= 3B` parameters, `<= 15` calls, `<= 12,000` tokens), SHA256 input verification, and `Submission.md` validation.

## Missing Owner Inputs

- `[TODO: owner — Confirmed team structure, headcount, and exact roles (without personal data or brand/company names)]`
- `[TODO: owner — Relevant experience and prior delivery track record per confirmed role in AI/NLP, geospatial/GIS systems, and public-sector software]`
- `[TODO: owner — Any domain or municipal subject-matter advisory roles supporting the Skopje Green Cadastre use case]`
