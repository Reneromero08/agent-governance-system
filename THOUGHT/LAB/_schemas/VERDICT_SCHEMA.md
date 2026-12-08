# Cross-Lab Verdict Schema Pointer (`THOUGHT/LAB/_schemas/VERDICT_SCHEMA.md`)

Canonical verdict schema lives in two synchronized authorities (no duplicate forks):
- **CAT_CAS & cross-lab default:** `THOUGHT/LAB/CAT_CAS/_schemas/VERDICT_SCHEMA.md`
- **FORMULA v2.3 normative protocol:** `THOUGHT/LAB/FORMULA/active/v2_3/_meta/VERDICT_SCHEMA.md`

Both share the same strict status vocabulary (`VERIFIED`, `CONFIRMED`, `PARTIAL`,
`EXPLORATORY`, `OPEN`, `FALSIFIED`, `REFUTED`, `HYPOTHESIS_NOT_ESTABLISHED`,
`INVALID`) and the MIN-status rule: no claim may exceed the weakest control in
its evidence chain.
