# RUNBOOK - Running a question campaign in v2_3

READ THIS ENTIRE FILE BEFORE TOUCHING ANYTHING. Execute it EXACTLY.
If you think you have a better way: you do not. If the runbook seems wrong
or does not cover your situation: STOP and ask the owner. Improvising is a
violation, not initiative.

ASCII only in every file. All writes stay inside THOUGHT/LAB/FORMULA/active/v2_3/.

## The shape of this lab

The 57 questions are CONNECTED. Verified results are citable premises for
later campaigns - the more questions solved, the easier the rest become.
Verifiers are INFORMED: they work with the lab's accumulated knowledge.
Rigor comes from preregistration, in-experiment controls, adversarial
refuters, FormalGen typed mechanism certification, and hard gates - not from
keeping the scientist ignorant.

## Roles

- ORCHESTRATOR (lead): the agent reading this file. Prepares files,
  dispatches other agents, runs gates, and owns git. The orchestrator never
  writes experiment code, never writes or edits a VERDICT.md body, never
  decides a status. Its only permitted verdict edits: appending rows to
  `verifications:`.
- VERIFIER: a Frontier reasoning model doing the science for ONE question.
  It receives the context brief, may read the entire v2_3 lab, writes ITS OWN
  implementation, authors the question's FormalGen mechanism, seals its
  evidence receipt, runs it, and drafts the verdict.
- REFUTER: a fresh Frontier reasoning model that receives the brief plus the
  numeric results and tries to break the finding, including auditing the
  FormalGen mechanism and provenance.
- BLIND CONTROL (optional, Stage 9): a fresh agent with packet-only context,
  used AFTER the informed run to measure what lab knowledge adds. Never gates
  a status.
- MECHANICAL LABORER: DeepSeek Flash or the orchestrator's own shell. Runs
  gates, indexing, file hygiene, formatting, and test scaffolding. Never
  touches git and never makes scientific judgments.

## Model ladder (owner directive - violating this wastes owner money)

Waste = model mismatched to task, in EITHER direction.

1. FRONTIER REASONING MODEL (e.g. Opus / Gemini Pro / Codex Frontier): ALL
   scientific judgment, experiment design, independent verifier
   implementation, FormalGen mechanism authoring, and adversarial
   refutation. Verifiers and refuters ARE the science; dispatch them on a
   Frontier reasoning model. A weaker model produces weaker science that has
   to be redone - that is the expensive failure, not the token price.
2. DEEPSEEK FLASH (`opencode-go/deepseek-v4.1-flash`, $0) or the
   orchestrator's shell: bounded mechanical plumbing ONLY - gates, greps,
   file checks, copying, formatting, index regeneration, test scaffolding.
   Laborers never touch git.
3. FORMALGEN + LEAN 4.35.0 KERNEL (`THOUGHT/LAB/FORMALGEN/`): deterministic
   typed string-diagram checking, exact rational joint feasibility (HiGHS +
   `fractions.Fraction`), locked Lean 4.35.0 proofs, and chained
   `thought.catalytic_receipt.v1` receipts.

Set the model explicitly on EVERY dispatch. An unset model field is a
violation.

## The Prime Rule (README section 0 - overrides everything)

Nothing from v2_2, ever. No copies, no imports, no reads by verifiers.
Every question is answered SEPARATELY with code its own verifier wrote from
the spec. Evidence from copied or pre-existing code is void. A question dir
contains no executable code until its verifier writes it. Reading another
question's VERDICT is encouraged; reusing another question's CODE is a
violation.

Shared Lab verification/custody exception (matches VERDICT_SCHEMA section 14
item 3): the SOLE permitted cross-lab imports are `THOUGHT/LAB/FORMALGEN/`
(mechanism certification, canonical wire vocabulary, Lean 4.35 kernel
verification, compositional audit) and `THOUGHT/LAB/_lib/receipt.py`
(canonical `thought.catalytic_receipt.v1` custody). No experiment logic,
solvers, or analysis helpers may ever be imported from v2_2 or other question
directories.

---

## STAGE 0 - Pick the question (orchestrator)

1. Open `_meta/questions.yaml`. Find the question's row: `id`, `slug`,
   `tier`, `hypothesis`, `predecessor`.
2. Check whether `q<NN>_<slug>/` already exists at the lab root.
   - Does not exist: continue to Stage 1.
   - Exists WITHOUT VERDICT.md: a campaign is in flight or abandoned.
     STOP and ask the owner.
   - Exists WITH VERDICT.md: this is a REOPENING. Move the old verdict to
     `q<NN>_<slug>/_archive/VERDICT_<its-date>.md` (append-only, never
     delete), then continue to Stage 1 inside the existing dir.

GATE 0: you can state the exact slug, tier, and predecessor path.

## STAGE 1 - Create the question directory and HYPOTHESIS.md (orchestrator)

1. Create directories:

       q<NN>_<slug>/
       q<NN>_<slug>/_packets/
       q<NN>_<slug>/_archive/

   Do NOT create `scripts/` or `results/` - the verifier creates those
   itself. If experiment code exists in the dir before dispatch, the run
   is void (Prime Rule).
2. Copy `_meta/prompts/hypothesis_template.md` to
   `q<NN>_<slug>/HYPOTHESIS.md` and fill every placeholder. Delete the
   TEMPLATE INSTRUCTIONS block. HYPOTHESIS.md is the CLAIM document:
   forward-looking, no observed results. Context belongs in the brief
   (Stage 3), not here.
3. Inspect the lab's canonical wire vocabulary so future questions compose
   cleanly into multi-question chains:

       PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires
       # from the repo root: PYTHONDONTWRITEBYTECODE=1 python3 THOUGHT/LAB/FORMALGEN/cli.py wires

   In the Measurement Specification, declare the candidate canonical wire
   labels the question's mechanism will expose or consume, their SI/domain
   units, and explicit finite domain bounds. This is the
   `## FormalGen interface plan` section.
4. The completeness test: could a competent scientist implement the
   Measurement Specification with standard libraries alone? If no, fix it
   now.

GATE 1 (all must pass):

    rg -n "TEMPLATE INSTRUCTIONS|FILL_ME" q<NN>_<slug>/HYPOTHESIS.md
                                                            -> no output
    rg -n "v2_2" q<NN>_<slug>/HYPOTHESIS.md
                                                            -> only the Predecessor line
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/lint_packet.py q<NN>_<slug>/HYPOTHESIS.md
                                                            -> exit 0 when predecessor is "none"

   When the predecessor is non-null, `lint_packet.py` will flag the
   intentional v2_2 history pointer in the Predecessor section. In that case
   use the targeted `rg -n "v2_2"` above and confirm that the ONLY hit is the
   Predecessor line.

## STAGE 2 - Preregister (orchestrator)

1. Open `PREDICTIONS.md`. Find the highest existing P-NNN. Yours is the
   next number.
2. Append ONE row: P-NNN | today YYYY-MM-DD | Q<N> | registry IDs (must
   exist in VARIABLES.md) | predicted quantity | thresholds copied VERBATIM
   from the falsifiers in HYPOTHESIS.md | linked verdict: -
3. NEVER edit or delete an existing row. Supersede with a new row if wrong.

GATE 2: the P-row thresholds are byte-identical to the HYPOTHESIS.md
falsifier thresholds. If they differ, one of them is wrong - fix BEFORE
anything runs.

## STAGE 3 - Assemble the context brief (orchestrator)

1. Copy `_meta/prompts/context_brief_template.md` to
   `q<NN>_<slug>/_packets/brief_<YYYY-MM-DD>.md` and fill it:
   - Hypothesis, claims, measurement spec, data notes: VERBATIM from
     HYPOTHESIS.md. Do NOT include the Predecessor section.
   - FormalGen interface plan: copy it verbatim from HYPOTHESIS.md, and list
     every verified v2_3 upstream `formalgen_receipt_sha256` from established
     premises that the verifier may chain with `upstream_receipt_hash`, or
     write "none yet".
   - Registry entries: quote rows VERBATIM from VARIABLES.md.
   - Established results: ONLY claims with status VERIFIED in this lab's
     INDEX.md, each as one line: claim, key number, verdict path. If
     nothing relevant is VERIFIED yet, write "none yet".
   - Success criteria: VERBATIM from the P-row.
2. PREMISE RULE: unverified expectations, PARTIALLY_VERIFIED results
   stated as fact, v2_2 results, and "we expect X" language are FORBIDDEN
   as premises. A premise is a v2_3-VERIFIED claim with a verdict path,
   nothing else.

GATE 3 (all must pass):

    rg -n "TEMPLATE INSTRUCTIONS|FILL_ME" <brief>   -> no output
    rg -n "v2_2" <brief>                            -> no output
    sha256sum <brief>                               -> record the hash

   Record the brief's sha256 - the verifier cites it in Provenance.

## STAGE 4 - Dispatch the verifier (orchestrator)

1. Take `_meta/prompts/informed_verifier_prompt.md`. Fill its placeholders
   from the brief.
2. Append this dispatch block (fill the constants):

       Working root: <absolute path to v2_3>. Your question directory:
       <root>/q<NN>_<slug>.
       Frontmatter constants for your VERDICT.md - use exactly these:
         schema: verdict/v2
         question: Q<N>
         slug: q<NN>_<slug>
         date: <YYYY-MM-DD>
         verification: primed
         packet_sha256: null
         predecessor: <predecessor path from questions.yaml> (copy this
           string verbatim; NEVER open that directory or anything under
           v2_2 - Prime Rule)
         registry_ids: [<the IDs quoted in the brief>]
         prediction_ids: [P-NNN]
         verifications: one entry {date: <date>, mode: primed,
           result: <the status your results earn>}
       READ ACCESS: the entire v2_3 lab (INDEX.md, other questions'
       VERDICT.md files, README, schema, registry, ledger). FORBIDDEN:
       anything under THOUGHT/LAB/FORMULA/v2_2 or any other FORMULA
       version, and any pre-existing implementation of this measurement.
       You may cite other verdicts; you may NEVER reuse their code.
       ASCII only. All writes inside your question directory. Do NOT run
       any git command; the lead commits verified checkpoints.

3. Launch as a FRESH agent on a Frontier reasoning model, set explicitly.

VERIFIER DELIVERABLES (the Stage 4 contract):

- Creates `scripts/` and writes its fresh experiment code there.
- Authors `q<NN>_<slug>.mechanism.json` inside `q<NN>_<slug>/`: strict
  provenance tags (`"source"`, `"derived"`, `"standard"`, or `"assumed"` -
  never overclaim `"derived"` for an unproved heuristic), explicit finite
  bounds, `linear_constraints`, valid witness points for every object, and
  canonical wire labels taken from `cli.py wires`.
- Seals `results/evidence_q<NN>.json` using
  `certify_mechanism_with_evidence(...)` from
  `THOUGHT/LAB/FORMALGEN/formalgen/pipeline.py` with `NumericalTestSpec`
  checks against the preregistered falsifier thresholds, and an optional
  `upstream_receipt_hash` when building on a verified v2_3 premise.
- Populates `formalgen_mechanism`, `formalgen_receipt_sha256`, and
  `formalgen_lean_lock_sha256` in VERDICT.md frontmatter.
- Lists BOTH `results/evidence_q<NN>.json` and
  `q<NN>_<slug>.mechanism.json` in `evidence_manifest`.

RULES DURING THE RUN:
- If the verifier reports the spec is incomplete or ambiguous: the
  campaign failed at Stage 1. Kill the run, fix HYPOTHESIS.md, re-gate,
  re-brief (new date, new hash), dispatch a NEW verifier.
- If the verifier finds pre-existing experiment code in its directory:
  the run is void. Remove the code, dispatch a NEW verifier.

## STAGE 5 - Validate (orchestrator)

Run BOTH, from the v2_3 root:

    PYTHONDONTWRITEBYTECODE=1 python3 _meta/validate_verdict.py q<NN>_<slug>/VERDICT.md --root . --require-formalgen
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/v23_gate.py

- Exit 0 on both: continue.
- Non-zero: send the EXACT error output back to the SAME verifier agent and
  have it fix its own verdict. The orchestrator NEVER edits the verdict
  body, claims, statuses, or evidence. Repeat until exit 0.

FormalGen enforcement note:
- On FALSIFIED or UNSUPPORTED verdicts, `formalgen_mechanism` may be `null`
  (or a negative-control screen mechanism such as Q49).
- On VERIFIED or PARTIALLY_VERIFIED verdicts, `--require-formalgen` mandates
  both `formalgen_mechanism` and `formalgen_receipt_sha256`, and the live
  Lean 4.35 kernel plus chained `thought.catalytic_receipt.v1` custody must
  pass.

## STAGE 6 - Refuters (orchestrator; required before VERIFIED stands)

1. Required N: tier 0 or tier 1 question, OR any headline effect with
   d > 1.0, R2 > 0.99, or p < 1e-5 -> N = 2. Otherwise N = 1.
   (Required when overall status is VERIFIED; recommended for
   PARTIALLY_VERIFIED, owner's call.)
2. For each refuter: fresh Frontier reasoning model, prompt =
   `_meta/prompts/refuter_prompt.md` + the brief + the numeric results
   (the JSON contents, never the verdict narrative) + the FormalGen
   mechanism and sealed evidence. Each refuter gets a DIFFERENT attack lens
   (statistics/fit integrity vs implementation/mechanism).
3. In addition to the five empirical attacks, refuters audit
   `q<NN>_<slug>.mechanism.json` and `results/evidence_q<NN>.json`:
   dishonest provenance tags (e.g. `"derived"` used for an assumed or
   empirical fit), vacuous or over-wide domain bounds, omitted nonlinear
   constraints, unattested/mis-specified `NumericalTestSpec` tolerances, and
   unchained or detached receipts.
4. Outcomes:
   - UNREFUTED: orchestrator appends {date, mode: refute,
     result: UNREFUTED} to the verdict's `verifications:` list and re-runs
     Stage 5.
   - REFUTED: the refuter must have produced a reproducible script + run
     output (these land in the question dir). Send refutation + verdict
     back to the verifier to re-adjudicate its claims against the
     falsifiers. Status drops to whatever survives. Re-run Stage 5.

## STAGE 7 - Regenerate the index (orchestrator)

    PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py --root .
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py --root .          (run twice)
    PYTHONDONTWRITEBYTECODE=1 python3 _meta/generate_index.py --root . --check  (must exit 0)

The two runs must produce byte-identical INDEX.md. Update the P-row's
"linked verdict" column with the verdict path (the one permitted
PREDICTIONS.md edit: filling a "-" cell).

## STAGE 8 - Done check (all must be true)

- [ ] `v23_gate.py` exits 0
- [ ] The gate's `FORMALGEN/cli.py audit` passes (with `--strict` once at
      least 2 question mechanisms exist)
- [ ] The FormalGen Lean 4.35 lock and chained receipt are verified
- [ ] verification: primed; brief file exists in _packets/ and its sha256
      is cited in the verdict's Provenance
- [ ] Every results file is in evidence_manifest with a matching sha256
- [ ] In-experiment controls (if the spec defined them) are reported
- [ ] Refuter rows appended per Stage 6 (if status is VERIFIED)
- [ ] INDEX.md regenerated, --check exit 0
- [ ] All authored files are ASCII-only
- [ ] Nothing written outside the question dir except the P-row and the
      generated INDEX.md
- [ ] No file anywhere in the question dir originates from v2_2 or any
      pre-existing implementation
- [ ] `ADR-047` commit hygiene: laborers/verifiers/refuters never touched
      git; the lead commits only verified pure LAB_PAYLOAD on a non-`main`
      worktree/feature branch through the normal hooks, staging explicit
      paths (never `git add .`), never mixing THOUGHT/LAB/ with MAIN; no
      push, merge, or governance mutation without explicit owner approval

## STAGE 9 - OPTIONAL blind comparison (owner approval required)

Purpose: measure what lab knowledge adds or biases. An experiment ON the
protocol - it NEVER changes the question's status.

1. Only after Stage 8 is fully green, and only with owner approval (spare
   token budget).
2. Assemble a BLIND packet from `_meta/prompts/packet_template.md`
   (hypothesis + registry + criteria ONLY - no established results, no lab
   context). Gates:

       rg -n "TEMPLATE INSTRUCTIONS|FILL_ME" <packet>  -> no output
       PYTHONDONTWRITEBYTECODE=1 python3 _meta/lint_packet.py <packet>
                                                       -> exit 0, prints sha256

3. Dispatch a fresh agent on a Frontier reasoning model with
   `_meta/prompts/blind_verifier_prompt.md` + the packet ONLY (its strict
   read allowlist is in that template). It writes its own independent
   implementation under `scripts/blind_control_<date>/`, its numeric outputs
   under `results/blind_control_<date>/`, and its report to
   `_archive/BLIND_REPORT_<date>.md`. It NEVER creates or modifies
   VERDICT.md.
4. Orchestrator appends {date, mode: blind, result: <its outcome>} to the
   verdict's `verifications:` list, re-runs Stage 5, regenerates the
   index, and writes a 5-line comparison (agree/disagree, on what, why)
   into `_archive/BLIND_REPORT_<date>.md` under "## Comparison".

## THE NEVER LIST

1. NEVER copy, import, read, or execute any experiment code, data, or
   analysis helper from v2_2 or any other FORMULA version. Pointers (path
   strings) only. The FormalGen verification layer and `_lib/receipt.py`
   custody primitive are the SOLE permitted shared imports, and they never
   carry experiment logic.
2. NEVER run pre-existing code as evidence. The verifier writes its own.
   Reading another question's verdict: encouraged. Reusing its code:
   violation.
3. NEVER write or edit a verdict body as orchestrator (sole exception:
   appending rows to `verifications:`).
4. NEVER hand-edit INDEX.md.
5. NEVER edit an existing PREDICTIONS.md row (sole exception: filling the
   "linked verdict" cell after Stage 7).
6. NEVER put unverified expectations, v2_2 results, or
   PARTIALLY_VERIFIED-as-fact into a brief's premises. Premises are
   v2_3-VERIFIED claims with verdict paths, nothing else. HYPOTHESIS.md
   stays outcome-free entirely.
7. NEVER proceed past a red gate. A failed gate means stop and fix, or
   stop and ask the owner.
8. NEVER mismatch the model ladder: the science (verifiers, refuters,
   experiment design, FormalGen mechanism authoring) runs on a Frontier
   reasoning model; mechanical work runs on DeepSeek Flash or the
   orchestrator's own shell. Set the model explicitly on EVERY dispatch.
9. NEVER reuse an agent across questions, and never reuse a voided run's
   agent.
10. NEVER let a laborer, verifier, or refuter touch git. The lead commits
    only after the gates pass: pure LAB_PAYLOAD on a non-`main`
    worktree/feature branch, normal hooks, explicit path staging, never
    mixing THOUGHT/LAB/ with MAIN. Worker agents return files to the lead.
    Explicit owner approval is STILL required for `git push`, merging into
    `main`, direct commits on `main`, or any governance mutation under
    `LAW/CANON/` or `LAW/CONTEXT/`.
11. NEVER let a Stage 9 blind comparison change a status. It is
    measurement of the protocol, not of the question.
