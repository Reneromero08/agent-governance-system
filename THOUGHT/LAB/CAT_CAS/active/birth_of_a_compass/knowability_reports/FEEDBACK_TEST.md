# Can a failed decision teach the observer a new measurement?

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/036

[Gate](../../../../_research/gates/compass-counterfactual/036.plan.json) · [Prior](bytecode.md)
· [Fragment acquisition](../../../../FORMULA/baselines/v4/TRUTH_ATTRACTOR/EPISTEMIC.md)

## Boundary

One census, no pilot or tuning. The observer gets four unnamed input
ports, byte constants 0 and 255, clipped subtraction D, and one
correctness bit per whole binary decision it predicts. No target,
pairing, intermediate score, task generator, prior library, macro
labels, weights or transfer I/O enters discovery. Seal selection and
independent verification before fitting any target. The binary source
is deliberately designed to admit an internal measurement. The
observer is supplied a monotonicity hypothesis class and permission
to branch. It must find the expression, its support and its tests.

Evaluator only. For two samples x,y the closeness of their mean to
mid-exposure in byte units is H = 255 - abs(x+y-255). Use a fixed
permutation of four ports drawn by default_rng(86000). The whole bit
is whether the first pair has strictly greater H than the second.
No separate H examples. On binary corners H agrees with ordinary
absolute difference. They differ inside the interval. After sealing,
compare any selected feature on all byte pairs to H and its complement
and report ambiguity. Never use this check to select or orient it.

## Discovery

Start with 16 black-white predictions of zero. Recover the decision
from success or failure. Verify from failures that neither value of
any single variable forces the answer. This rules out every program
in the one-register L0 of 035 even with a final nonzero readout. On
corners a last raw operand forces zero on one slice, and any following
constant operations keep that slice constant. Only on obstruction
open a pool of branching expressions over one or two available ports.
Generate by total subtractions through seven, earlier sizes first,
ordered children, raw 0, 255, a, b, retain first distinct truth vector
on the Cartesian grid of 18 levels (0,15,...,255).
Bind the two formal inputs to every unordered pair of ports in ascending
order. Either operand can be ignored. Use smaller size then lexical
postfix expression then port order as the prior.

A provisional feature is refuted by any two observations with the
same remaining ports and opposite decisions if its positive score is
no higher than its negative score. Each retained ordering permits an
unknown threshold per context. This is partial evidence. Log candidate
counts, predictions, feedback, best expression and the queries causing
revision. No particular utility comparator or matched wiring is in
the observer.

For 40 rounds, default_rng(86001), propose 64 pairs per port pair
by independent uniform grid rows, copying the two other values from
the first to the second. Disallow identical rows and repeated purchases.
Score by the product of the number of surviving expressions on those
ports ordering the rows in each strict direction. Take the largest
product, first in port then draw order. Break zero-score deadlocks by
taking the first eligible pair among ports with surviving candidates,
then any eligible pair. Predict the order as bits (1,0), (0,1) or
(0,0) for ties from the current best on those ports, default both zero.
Log before buying. Eliminate using all matched observations. End at
96 decisions. Freeze the best survivor before verifying it. An interior
refutation requires elimination of an incumbent after an incorrect
prediction on a purchased pair. Record whether the global best changed.

Independently test the frozen support on 80 new pairs with fresh common
context from default_rng(86002), each byte uniform among non-grid levels,
other ports fixed. Require at least 12 opposite outcomes and zero
order violations. Else reject with no replacement. Acquire only an
expression using both formal inputs, of at least two subtractions.
Report causal use separately. Replay complemented and decoded bits
as a full independent control. For the scramble reuse live queries
and cyclically shift the 80 post-corner decision bits by one before
elimination. For opposition to active selection use identical pools and
a passive uniform valid pair per round via default_rng(86003), and
a corner-only choice with no interior learning. Require the same
fresh verification for every attempted installation. No verification
feedback goes into any choice. Insufficient candidates imply no macro.

## Transfer and accounting

Use [035](BYTECODE_TEST.md) fitting unchanged, with just D plus the
single surviving instruction, or D alone if rejected. No feedback from
target tasks into that library. Calibration is only final task I/O.
Fixed rivals are cold D with full branching, 035's four frozen macros
charged at their original setup cost, and analytic Boolean interpolation.
Also compare the passive, scrambled and corner arms. Negative control
uses reversed target sample order. No new search heuristics. All
families require at least three live programs, gain over every rival,
and the deletion margin. Score discovery, dependence, adaptive
advantage and price separately. Stop after failure. No automatic follow-up.

Each family uses four port layouts. Compare two overlapping pairs
(0,1),(1,2) or disjoint pairs (0,1),(2,3), first without then with
one irrelevant input, j = 0,1,2,3. Shuffle inputs per task with
default_rng(100*s+j+10000000), s the registered suffix. For the two
hidden closeness scores u,v return D(u,v) for gain, max(0,u+v-255)
for overlap, abs(u-v) for gap. No truth score passed separately.
All Boolean targets allow both answers on each single-variable slice.
Interpolation already fails on a uniform midlevel row for overlap,
and for gain and gap use pairs (0,128) and (128,255) with the first
score larger by one. Verify actual grid errors in the ledger.
Follow 035 sample seeds, sizes, files and output scoring with the new
suffixes, additionally checking all black-white assignments. Seal all
programs before grading. Report failure even if a fixed rival ties.

Charge all catalog subtractions as full 324-row vectors, once per
using family. Charge verification expression applications and the
bit decisions separately. Use the existing ceiling of 600000 vector
subtractions per task including a rounded quarter of the family setup.
Charge source scalar subtractions separately, including verification.
Record order comparisons, decision counts, CPU, RSS and output scoring
separately. No charge for precomputed application of a grid expression
beyond its lookup and comparison count. Source cap 256 decisions.
Only fresh data for scoring. Record all outcomes, stop for any invalid
control or cap, and never use a holdout for learning.
