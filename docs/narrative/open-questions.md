# Open Questions for the Project Owner

Before finalizing and submitting the Funding Portal application (submission deadline `13.12.2026`), the following owner inputs and decisions are required. Every missing item in the narrative drafts is marked `[TODO: owner]`.

## 1. Funding Portal Format and Submission Rules

- [ ] **Exact Portal questions and limits:** Provide the exact question text and word/character limit for every Funding Portal form field so the current drafts (`< 500` words each) can be mapped and adjusted to fit.
- [ ] **Personal data and brand-name rules on the Portal:** Confirm how the challenge rule prohibiting personal data and brand names applies to each Portal field, and whether the open-weight `1.7B Q8_0` Apache-2.0 model checkpoint should remain generic or be named in a technical field.

## 2. Skopje Problem, Use Case, and Governance (`problem.md`, `solution.md`, `use-case-alignment.md`)

- [ ] **Skopje datasets, formats, CRS, and OCR needs (`problem.md`, `use-case-alignment.md`):** Actual permit, urban-plan, and Green Cadastre datasets and file formats in Skopje, target coordinate reference system (requiring new projection code beyond `geo.py`), and whether scanned-document OCR is required.
- [ ] **Legal and cloud-processing rules (`problem.md`):** Municipal legal, privacy, and cloud-processing constraints governing City of Skopje planning and permit records.
- [ ] **Permit/plan volumes and baseline effort (`problem.md`):** Annual number of building permits and urban plans reviewed, Green Cadastre record counts (trees, parcels, districts), baseline manual cross-check time, and applicable municipal bylaws.
- [ ] **Target municipal users and workflow (`solution.md`):** Target City of Skopje departments/roles, planned user interface or GIS integration, and Macedonian/Cyrillic/multilingual document scope.
- [ ] **Municipal engagement and GIS licensing (`use-case-alignment.md`, `plan-and-risks.md`):** Stakeholder consultations or letters of support, planned Skopje prototype district/workflow, and formal licensing path for the City of Skopje's public GIS portal data.

## 3. Impact, Team, Responsible AI, and Prototype Plan (`impact.md`, `team.md`, `responsible-ai.md`, `plan-and-risks.md`)

- [ ] **Measurable KPIs and sustainability (`impact.md`):** Quantified targets (review time saved, municipal users/citizens reached, green-space conflict detection KPIs) and planned hosting/maintenance ownership.
- [ ] **Confirmed team roles and track record (`team.md`):** Team structure, headcount, exact roles, relevant experience per role (without personal data or brand/company names), and any municipal/domain advisory roles.
- [ ] **Human-in-the-loop and evaluation policy (`responsible-ai.md`):** Advisory-only municipal review protocol (no automated permit approvals/rejections) and planned bias, accessibility, and Macedonian/multilingual evaluation.
- [ ] **Subsequent Skopje prototype roadmap and budget (`plan-and-risks.md`):** Programme stages, milestones, timeline, deliverables, and resource/budget plan.
