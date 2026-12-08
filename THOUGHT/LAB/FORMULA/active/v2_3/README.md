# Living Formula v2.3 - Lab Rules

This directory is a fresh evidentiary restart of the Living Formula research
program. It is a FormalGen-certified, Lean 4.35-backed lab: every question is
answered by fresh experiment code, and every non-trivial result must survive
typed mechanism certification and chained `thought.catalytic_receipt.v1`
custody before it can stand. ASCII only in every file.

---

## 0. THE PRIME RULE: nothing from v2_2. Ever.

Owner ruling, 2026-06-12. This rule overrides everything else in this file.

- NO file from v2_2 (or any other FORMULA version) is ever copied into v2_3.
  Not scripts, not libraries, not data, not "just this once."
- NO v2_3 experiment code ever imports from, executes, or reads v2_2 code.
  v2_2 is read-only HISTORY for humans. It is off-limits to verifiers
  entirely.
- Every question is answered SEPARATELY: the verifier assigned to a question
  writes its OWN experiment implementation from that question's Measurement
  Specification, inside `q<NN>_<slug>/scripts/`. No experiment code, solver,
  or analysis helper is shared between questions or imported from any prior
  FORMULA version.
- SHARED LAB VERIFICATION/CUSTODY EXCEPTION: the SOLE permitted cross-lab
  imports are `THOUGHT/LAB/FORMALGEN/` (mechanism certification, canonical
  wire vocabulary, Lean 4.35 kernel verification, compositional audit) and
  `THOUGHT/LAB/_lib/receipt.py` (canonical `thought.catalytic_receipt.v1`
  custody). These are verification and custody infrastructure only. They must
  never carry question-specific experiment logic, and importing them never
  excuses reusing someone else's measurement implementation.
- Evidence produced by copied or pre-existing experiment code is INVALID,
  regardless of what it shows. A verdict built on it is void.
- The only other shared artifacts in this lab are: the schema, the variable
  registry (VARIABLES.md), the preregistration ledger (PREDICTIONS.md), the
  question catalog (_meta/questions.yaml), and the tooling in _meta/.
- A question directory contains NO executable experiment code until its
  verifier writes it. If code exists in a question dir before the verifier
  starts, the run is contaminated.

Why this rule exists: v2_2's claims were entangled with one particular
implementation and its bugs. Re-running inherited code only replays the
recording. Independent reimplementation from spec is the only reproduction
that counts -- same math through different code, or it does not copy.

## 1. Fresh start

- NO status is imported from v2_2. Every prior top label is void here.
- All 57 questions begin OPEN. OPEN means: no VERDICT.md exists for that
  question directory yet.
- A status is earned ONLY through the protocol in this README and
  `_meta/VERDICT_SCHEMA.md`. There is no other path.
- v2_2 material may be cited as `predecessor` provenance (a path pointer,
  nothing more), never as evidence and never as code.

## 2. Generated index

- `INDEX.md` is GENERATED. Never hand-edit it.
- Regenerate: `PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py`
- CI-style check: `PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py --check`
  (byte-compare).
- Index hypothesis text comes only from `_meta/questions.yaml`; verdicts can
  never inject text into the index.

## 3. Status discipline

Ascending total order:

    FALSIFIED < UNSUPPORTED < PARTIALLY_VERIFIED < VERIFIED

- MIN rule: a verdict's overall status equals the MINIMUM over its claims'
  statuses. The validator recomputes it; you cannot assert it.
- Floor rules:
  1. Empty evidence_manifest => every claim must be UNSUPPORTED or
     FALSIFIED.
  2. Any VERIFIED or PARTIALLY_VERIFIED claim must cite at least 1 evidence
     path from the manifest.
- Legacy vocabulary (CONFIRMED, "PARTIALLY VERIFIED" with a space, boundary
  qualifiers) is invalid and fails validation.
- `OPEN` exists ONLY at the `INDEX.md` level. It never appears inside a
  VERDICT.md.

## 4. Containment

- ALL experiment writes land inside `THOUGHT/LAB/FORMULA/active/v2_3/`.
  No exceptions.
- There is NO vendoring. The ONLY shared Lab code a question may import is
  the FormalGen verification layer (`THOUGHT/LAB/FORMALGEN/`) and the receipt
  custody primitive (`THOUGHT/LAB/_lib/receipt.py`). No experiment logic,
  solver, or analysis helper may be imported from v2_2, another FORMULA
  version, or another question directory.
- Large read-only caches (e.g. HF model caches under
  `LAW/CONTRACTS/_runs/`) may be READ via environment variables. Never
  written, never copied in.

## 5. How a question gets answered (FormalGen lifecycle)

AGENTS: do not work from this summary. Execute `_meta/RUNBOOK.md` exactly --
it is the step-by-step law with gates and copy-paste commands. Templates live
in `_meta/prompts/`.

The questions are CONNECTED. Solved questions make the next ones easier:
verified results are citable premises for every later campaign. The verifier
is INFORMED -- it works with the lab's accumulated knowledge, not in the
dark. FormalGen makes the connections checkable: canonical wire labels,
typed signature compatibility, exact rational joint feasibility, and chained
receipts replace prose bridges.

Per question, the lifecycle is:

0. SELECT: read the catalog row and establish slug, tier, and predecessor
   pointer (a pointer only; never opened).
1. HYPOTHESIS.md: claims, byte-identical falsifier thresholds, a complete
   Measurement Specification, and a FormalGen interface plan (candidate
   canonical wire labels, SI/domain units, finite domain bounds, and any
   expected composition with a verified v2_3 mechanism).
2. PREREGISTER: append one P-NNN row to PREDICTIONS.md BEFORE anything runs,
   with thresholds copied verbatim from the falsifiers.
3. CONTEXT BRIEF: hypothesis plus registry quotes plus success criteria plus
   ESTABLISHED RESULTS, and the FormalGen interface plan with any verified
   upstream `formalgen_receipt_sha256` values the verifier may chain from.
4. VERIFIER (Frontier reasoning model, informed): receives the brief and may
   read the entire v2_3 lab. It writes its OWN experiment code in
   `q<NN>_<slug>/scripts/`, authors
   `q<NN>_<slug>/q<NN>_<slug>.mechanism.json` with honest provenance and
   finite domains, seals `results/evidence_q<NN>.json` through
   `certify_mechanism_with_evidence(...)`, and records the FormalGen fields
   in VERDICT.md. Still off-limits: v2_2, every other FORMULA version, and
   any pre-existing implementation of the measurement.
5. VALIDATE with `_meta/v23_gate.py`, the single cross-platform gate
   (`PYTHONDONTWRITEBYTECODE=1 python3 _meta/v23_gate.py`), which runs
   `validate_verdict.py --require-formalgen`, the index byte-check, the
   schema fixtures, the FormalGen audit, and the ASCII check.
6. REFUTERS (required before VERIFIED stands): fresh adversarial Frontier
   agents attack the result -- permutation/shuffle controls, seed
   sensitivity, threshold gaming, ablations, mundane alternatives, AND the
   FormalGen mechanism/provenance specification. N = 2 for Tier 0/Tier 1
   questions or extraordinary effects (d > 1.0, R2 > 0.99, p < 1e-5); else
   N = 1. VERIFIED stands only if all return UNREFUTED.
7. INDEX regenerates. The status is whatever the verdict earned.
8. DONE: `v23_gate.py` exits 0, the Lean 4.35 lock and chained receipt are
   verified, files are ASCII-only, and ADR-047 commit hygiene is satisfied.

### Optional Stage 9 blind comparison (owner's call, spare tokens only)

AFTER an informed run completes, a BLIND control agent may be dispatched on
the same question: packet-only context (`lint_packet.py` enforced), zero lab
knowledge, its own independent implementation. Its outcome is appended to
the verdict's `verifications:` list (`mode: blind`) and compared against the
informed run -- measuring what lab knowledge adds or biases. This is an
experiment ON the protocol. It NEVER gates the question's status. The blind
agent writes ONLY to `results/blind_control_<date>/` and
`_archive/BLIND_REPORT_<date>.md`; it NEVER creates or modifies VERDICT.md.

## 6. Controls

- Q25 (`q25_sigma_derivation`) is the POSITIVE control: a sound pipeline
  should verify it from spec with fresh code. If the protocol cannot verify
  Q25, the instrument is broken.
- Q49 (`q49_df_alpha_8e`) is the NEGATIVE control: a sound pipeline should
  falsify it from spec with fresh code. If the protocol verifies Q49, the
  instrument is broken.
- Run both controls first, before trusting any other verdict produced by this
  protocol. They calibrate the instrument.
- Inside each experiment, the Measurement Specification should define its own
  controls where applicable (null/scrambled input that must show nothing;
  known-answer input that must show signal). The verifier runs and reports
  them alongside the main result.

## 7. Preregistration

- `PREDICTIONS.md` is an append-only ledger. Every quantitative prediction
  gets a P-NNN row BEFORE the experiment runs.
- The P-row thresholds must be byte-identical to the falsifier thresholds in
  HYPOTHESIS.md.
- A blind verdict with no prediction rows fails validation (E_PREDICTION).

## 8. Layout

    v2_3/
      README.md            this file
      INDEX.md             generated; do not edit
      PREDICTIONS.md       append-only preregistration ledger
      VARIABLES.md         variable/instrument registry (registry_ids rows)
      V2_2_RECONCILIATION.md  audit record of v2_2 (history, not evidence)
      _meta/
        RUNBOOK.md         the campaign law
        VERDICT_SCHEMA.md  normative verdict schema
        v23_gate.py        single cross-platform verification gate
        validate_verdict.py  verdict validator (--require-formalgen)
        generate_index.py  deterministic index generator
        lint_packet.py     blind-packet hygiene linter
        test_v23_formalgen.py  FormalGen integration regression tests
        test_generator.py  schema fixture runner
        prompts/           templates and agent prompts
        fixtures/          positive and red-team fixture trees
      q<NN>_<slug>/        one directory per question, created when its
                           campaign starts:
        HYPOTHESIS.md
        _packets/          context briefs (and blind packets, Stage 9)
        scripts/           verifier-authored fresh experiment code
        q<NN>_<slug>.mechanism.json  FormalGen typed mechanism record
        results/
          evidence_q<NN>.json        chained sealed evidence receipt
        VERDICT.md
        _archive/          superseded verdicts and blind reports

## 9. Verdict files

See `_meta/VERDICT_SCHEMA.md` for the full normative schema (frontmatter
fields, body sections, error codes). Summary: YAML frontmatter
(schema: verdict/v2), claims with falsifiers, hashed evidence manifest,
required body sections Hypothesis / Claims / Method / Results / Status /
Provenance, single `**Status:**` line matching frontmatter. On VERIFIED and
PARTIALLY_VERIFIED verdicts, the FormalGen fields `formalgen_mechanism`,
`formalgen_receipt_sha256`, and `formalgen_lean_lock_sha256` are required
under `--require-formalgen`; the evidence manifest must list both the
mechanism JSON and `results/evidence_q<NN>.json`. Verdicts must state under
Provenance who authored the implementation; evidence from code the verifier
did not write itself is invalid (Prime Rule).

## 10. Model ladder (owner directive - violating this wastes owner money)

Waste = model mismatched to task, in EITHER direction.

1. FRONTIER REASONING MODEL (e.g. Opus / Gemini Pro / Codex Frontier): ALL
   scientific judgment, experiment design, independent verifier
   implementation, FormalGen mechanism authoring, and adversarial
   refutation. The science runs here; a weaker model produces weaker science
   that has to be redone.
2. DEEPSEEK FLASH (`opencode-go/deepseek-v4.1-flash`, $0) or the
   orchestrator's own shell: bounded mechanical plumbing ONLY -- gates,
   indexing, file hygiene, formatting, and test scaffolding. Laborers never
   touch git. Mechanical work never burns a Frontier model.
3. FORMALGEN + LEAN 4.35.0 KERNEL (`THOUGHT/LAB/FORMALGEN/`): deterministic
   typed string-diagram checking, exact rational joint feasibility (HiGHS +
   `fractions.Fraction`), locked Lean 4.35.0 proofs, and chained
   `thought.catalytic_receipt.v1` receipts.

Set the model explicitly on EVERY dispatch. An unset model field is a
violation.

## 11. Quick reference

Run from the `v2_3/` directory unless noted.

    # Full gate: verdicts + FormalGen + index + fixtures + ASCII
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/v23_gate.py

    # Validate one verdict with FormalGen enforcement
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/validate_verdict.py \
        q<NN>_<slug>/VERDICT.md --root . --require-formalgen

    # Confirm INDEX.md is byte-current
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py --root . --check

    # Canonical wire labels and aliases (compose mechanisms without new search)
    PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires

    # Composition, provenance, and custody audit (from the repo root)
    PYTHONDONTWRITEBYTECODE=1 python3 \
        THOUGHT/LAB/FORMALGEN/cli.py audit THOUGHT/LAB/FORMULA/active/v2_3 --strict

Commit hygiene follows `ADR-047` and `THOUGHT/LAB/LAB_CONTRACT.md`: laborers,
verifiers, and refuters never touch git; once the gates pass, the lead agent
may commit verified pure LAB_PAYLOAD checkpoints on a non-`main` worktree or
feature branch through the normal hooks. Explicit owner approval is still
required for `git push`, merging into `main`, direct commits on `main`, or any
governance mutation under `LAW/CANON/` or `LAW/CONTEXT/`.
