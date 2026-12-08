# TEMPLATE INSTRUCTIONS - DELETE THIS ENTIRE SECTION BEFORE SAVING
#
# Copy this file to q<NN>_<slug>/HYPOTHESIS.md and fill every FILL_ME.
# Rules (Gate 1 in _meta/RUNBOOK.md checks them):
# - Forward-looking only. NO status words, NO prior results, NO observed
#   numbers from any earlier version, NO references to any pre-existing
#   implementation, NO inherited seeds.
# - Thresholds in falsifiers ARE required - they are predictions, not
#   results.
# - The Measurement Specification must pass the stranger test: someone with
#   only that section and standard libraries can implement the experiment.
#   Pin only the parameters the claim depends on; everything else is
#   explicitly the verifier's choice.
# - The FormalGen interface plan must use exact canonical wire labels from
#   `PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`, with
#   SI/domain units and explicit finite domain bounds.
# - ASCII only.
# - When done: delete this whole block, run
#       PYTHONDONTWRITEBYTECODE=1 python3 _meta/lint_packet.py q<NN>_<slug>/HYPOTHESIS.md
#   and require exit 0 (when the Predecessor is "none"; otherwise use the
#   targeted rg check in RUNBOOK Gate 1).
# END TEMPLATE INSTRUCTIONS

# Q<FILL_ME_NUMBER>: <FILL_ME short title>

## Hypothesis

<FILL_ME: one paragraph. What is predicted to be true, and by what
mechanism. Forward-looking, falsifiable, self-contained.>

## Claims

### C1: <FILL_ME one-line claim>

<FILL_ME: one or two sentences making the claim precise.>
**Falsifier:** <FILL_ME: the concrete observation, with numeric thresholds,
that would falsify this claim.>

### C2: <FILL_ME - add or remove claims as needed; every claim gets its own
falsifier>

<FILL_ME>
**Falsifier:** <FILL_ME>

## Measurement specification

<FILL_ME: the complete recipe. Substrate and setup; procedure step by step;
parameters - state which are PINNED (the claim depends on them) and which
are IMPLEMENTER'S CHOICE (each choice must be documented in the report);
quantities to record; exactly how each statistic in the falsifiers is
computed (estimator, error bars, fit method). A stranger implements from
this section alone.>

## FormalGen interface plan

<FILL_ME: candidate canonical wire labels, copied exactly from
`PYTHONDONTWRITEBYTECODE=1 python3 ../../../FORMALGEN/cli.py wires`, each with
its SI/domain units and declared finite domain bounds. State whether this
question is expected to compose with any other v2_3 question mechanism (or
"none" when the question stands alone). Concrete upstream receipt hashes go in
the Stage 3 context brief, not here. Never overclaim: an unproved relation is
"assumed", not "derived".>

## Data and dependencies

<FILL_ME: datasets or caches (read-only repo paths and the env vars to
reach them, if any); pip packages; runtime class (CPU/GPU, rough minutes).
If the experiment generates its own data, say so.>

## Predecessor

<FILL_ME: repo-relative v2_2 path from _meta/questions.yaml, or "none".
This is a history pointer. It is never read by any agent in this lab.>
