# Reader 80 | Finding a mistake and locating its cause

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run80.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge exclusions and locate counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped on both registered margins

[Protocol](protocol80.md) frozen at 387d268f6 · [Gate](../../../../../_research/gates/compass-semiosis/003.result.json) · [Scores](counts80.json) · [Raw queries and replies](traces80.json)

## A wrong belief that the reader corrected

Seed 791103, lamp 1, zero-based. At the second purchase the only
smallest explanation used bits 0, 2 and 3 (mask 13). State 19 had
returned 1. The reader chose state 243, changing bits 5, 6 and 7.
Every fitted minimum predicted 1. The simulator returned 0.

The reader bought state 51 and got 0. Now 19 and 51 differ only in
bit 5. This forced bit 5 into every consistent explanation. The first
surprise left four smallest masks, 45, 141, 170 and 172. The follow-up
left 45 and 172. The actual mask was 172. It learned a necessary
dependency while the full law remained unresolved.

## Invariant and scope

Let U be the union of current minimum input sets for a lamp. Change
only coordinates outside U from an observed anchor. Along any path
flipping each differing bit once, all fitted minima predict the anchor
reading. If the new reading differs, some adjacent edge must disagree.
After a midpoint observation, retain a half with unequal endpoints.
The projection onto U stays fixed. A path of length d costs at most
ceil(log2 d) further observations to isolate one such edge, assuming
the path is accessible. No monotonicity or unique cause is required.
Any deterministic projection explaining both endpoints must include
their sole differing coordinate. This proves relevance in at least
one context. It does not prove an effect in every context. Equal endpoint
readings also cannot certify irrelevance, as two parity flips show.

[FormalGen](certify80.py) verified the [single-edge necessity and
one-step halving lemmas](Omission.lean), rejecting two statement edits.
Certificate 4e62ebaf92dbeceffd4648946ea816a2449c969e8cb1588e4889a67509127341.
The logarithmic bound follows by iteration. The Python controller and
empirical counts are outside Lean. The [independent audit](audit80.py)
rebuilds every local ranking, claim and legal path from raw projection
dictionaries, checks payment timing, and verifies necessity immediately
after each localization. This addresses the risk that later rows could
retroactively supply the missing witness.

## Does this pay for itself?

Each structured bank has 32 fresh machines and 1,024 held-out pairs.
A pair earns +1 for both starts correct, −1 for any wrong release and
zero for abstention. Results describe these finite panels only.

| Net score | Arbitrary small tables | Interactions | Dense stress |
|---|---:|---:|---:|
| Challenge and localize | 775 | 942 | −122 |
| Same challenges without localization | 776 | 942 | −75 |
| One-bit challenges | 742 | 924 | −70 |
| First remaining shuffled row | 826 | 954 | −193 |
| Direct ambiguity | 876 | 985 | −354 |
| Reader 79 coverage | 883 | 987 | −294 |
| Erase all four purchases | 713 | 921 | −258 |

The local arm made 815 correct, 40 failed and 169 skipped decisions
on arbitrary tables, then 942 correct, zero failed and 82 skipped on
interactions. Against erasure 18 wrong decisions became correct and
three correct decisions became wrong. Other changes involve abstention.
The best rival led by 108 and 45, missing the required +20 for the
candidate on both. Stop tuning this mechanism.

On structured machines 16 of 1,225 targeted lamp predictions failed,
each with a unique minimum. Fifteen purchases triggered localization
across 15 machines, one purchase contradicting two lamps. The reader
followed the first violated lamp each time. All 15 isolated variables
were absent from every minimum immediately before that challenge.
None was required by all minima immediately after the challenge alone.
All 15 became mandatory after spending 25 additional readings total
within the per-scene caps. The no-error identity control had 24 correct
predictions and zero contradictions.

The localization policy beat plain challenges on three machines, lost
on four and tied on 57 by net score. In a retrospective comparison,
count distinct lamp and bit pairs excluded by every **initial** minimum
with an observed single-bit disagreement after four purchases. Local
found 14, one-bit probing 10, plain 2, coverage 3, ambiguity 3 and
random 4. These include incidental edges. The initial benchmark differs
from exclusion at the moment of the challenge. This is a diagnostic,
not the registered objective. Dense stress yielded 65 localizations
but only 58 correct decisions, 180 failed and 786 skipped. Merely
counting discoveries would reward an especially poor predictor here.

## What was supplied and what ran

I supplied the preference for small supports, distance objective,
legal path rule and bisection. The [reader](reader80.py) inferred which
bits to ignore, chose anchors and states, made predictions and followed
actual replies without access to the generator or targets. Each acquired
row returns all six lamps. The [harness](run80.py) passes a restricted
dictionary of 176 available states, with the first 16 observations given.
Each arm spends four fresh rows and can read one terminal lamp per
start. The [grader](grade80.py) uses independent scene reconstruction
and Reader 79 consensus on the resulting rows, including midpoints.
Cost matching concerns observations. The policies do different amounts
of computation. Comparing local to plain measures the allocation of
queries, not a separate effect of the stored witness.

The [EIGEN_BUDDY journal](refutations80.holo) records the 80 localized
lamp and bit pairs across all banks after acquisition. It is archival.
The predictions still require the observed rows. The 48,676-byte packet
includes inherited state. Writes covered 41 distinct symbols, 2,718,792
raw page bytes and 10,352 encoded delta characters. Restart read 171
pages with 7,820 weight queries and verified the prior register.
Collection and journaling took 118.05 s and 510,404 KiB peak RSS.
Grading took 1.81 s, the additional audit 1.61 s. No efficiency claim.

Use AGS Linux Python and Lean 4.35.0 in this directory.

    python -B run80.py check
    python -B grade80.py check
    python -B audit80.py
    python -B certify80.py

OpenCode Go deepseek-v4.1-flash supplied three explorations, three
drafts and three fresh reviews without helpers. I checked the proposed
counterexample against the retained midpoint rows. All purchases are
present. The separate chronological audit also rules out using future
readings to certify a current edge.
