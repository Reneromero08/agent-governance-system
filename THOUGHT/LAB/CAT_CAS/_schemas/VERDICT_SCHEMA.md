# CAT_CAS Verdict Schema Reference (`cat_cas.verdict/v1`)

Adapted from `THOUGHT/LAB/FORMULA/v2_3/_meta/VERDICT_SCHEMA.md` (Pass `L1-00`) to
bring formal blind-verifier discipline, append-only preregistration, and MIN
status aggregation into `CAT_CAS`. ASCII only in all files.

## 1. Status Enum (Ascending Total Order)

```text
FALSIFIED < UNSUPPORTED < PARTIALLY_VERIFIED < VERIFIED
```

- Overall `status` MUST equal the MIN over `claims[].status` (mismatch = `E_STATUS_NOT_MIN`).
- Legacy unqualified labels (`CONFIRMED`, `PROVEN`, `CROSSED` without harness receipt) are forbidden.
- Exploratory discovery screens MUST declare `claim: NONE` and never emit a `VERDICT.md`.

## 2. Frontmatter Fields (`VERDICT.md`)

- `schema`: `cat_cas.verdict/v1`
- `target_wall`: `C-Wall 0 | C-Wall 1 | C-Wall 2 | C-Wall 3 | C-Wall 4 | infrastructure`
- `experiment_id`: canonical ID (e.g. `E182`, `moonshot_b1_01`)
- `date`: `YYYY-MM-DD`
- `frame`: `bridge | readout | calibration | exploration`
- `carrier`: `catalytic_tape | qemu_tape | qemu_phase | software_orbit | cache_residency | phase_cavity | audio | pdn_lockin | mixed | none`
- `status`: enum (`FALSIFIED | UNSUPPORTED | PARTIALLY_VERIFIED | VERIFIED`)
- `verification`: `blind | primed` (blind verifiers reimplement from spec without copying solver code -- FORMULA v2.3 Prime Rule)
- `prediction_ids`: list of append-only `P-NNN` entries in `PREDICTIONS.jsonl`
- `claims`: list of `{id, text, status, falsifier, key_results, evidence}`
- `evidence_manifest`: list of `{path, sha256}` (relative paths inside experiment dir; verified on disk)

## 3. Calibration Controls

Any new verification instrument MUST pass both a positive control and a negative control
before adjudicating a live frontier candidate:
- **Positive control:** known true invariant (e.g. `FORMULA` Q25 or exact SHA-256 tape restoration).
- **Negative control:** known null/smuggler (e.g. `FORMULA` Q49 or `_lib/no_smuggle_gate.py --self-test` catching `reads_d` / `reads_sin` while passing `useless_even` as `FAIL_CHANCE`).

## 4. Salvage Separation Rule

- **Evidence hygiene:** bugs in a retired implementation invalidate its *evidence* (`EVIDENCE_INVALID_DO_NOT_CITE`); never copy old code into a blind rerun.
- **Idea salvage:** mathematically sound mechanisms in archived/deprecated directories are tagged `IDEA_GOLD_REIMPLEMENT` in `archive/SALVAGE.md` and reimplemented cleanly from spec.
