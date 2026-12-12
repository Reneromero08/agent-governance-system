# Can the Compass decide how many prime coefficients it needs?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B adjudicate.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a computation or request more information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite comparison of hand-designed adaptive rules

**The registered policy missed its target. It passed 105/112.** Its two
estimates could agree while sharing a poor estimate of the spectral
parameter. A separate rule that checked this shared fit passed 112/112
on the same band. See the [fresh transfer](../spectral_150_160/README.md)
for the test of that repair outside its design panel.

## A decision before seeing any answers

The [protocol](PROTOCOL.md) and three separate input packets were
committed at 16119574. The [observer](adaptive.py) receives only a stream
of labeled prime weights, in a shuffled panel. Each starts at nine.
It compares the first three positive roots using Gaussian widths 4 and 6.
If their maximum discrepancy is at most .004 it accepts width 6. Otherwise
it tries width 8 on the same data, comparing with width 6. If that fails
it buys more coefficients, with available budgets of 10, 11, 13 and 16.
It can abstain. Each decision precedes the fourth-root prediction.
The 130–140 panel helped tune this heuristic. The .004 agreement rule
is an internal warning threshold, distinct from the .03 scoring tolerance.

The [original decisions](blind.json) were committed at 840f2646.
Eight inferred radii were outside the cohort interval. This observation
prompted the [exploratory rule](FIT_CHECK.md) before wave or reference
scoring. The rule checks the normalized reflection defect on fitted and
interleaved points. A defect above $10^{-6}$ triggers a new fit over a
narrower log-coordinate range. If both fits fail, request more primes.
The new rule sees neither the interval membership nor the wave seed.
Both sets of decisions reproduced byte for byte after truncating every
input stream to the prefix that observer actually consumed.

The [matches](matches.json) and both runs were sealed at 8a462961.
The evaluator requires a unique row and column at .03 on the first
three roots and checks the fourth against a separate direct Mellin
calculation at .03. One or more failed steps count as an end-to-end
miss. The inputs come from the same release. The methods share the
modular model. The ±192 integration range covers this higher band and
applies to every method. [Complete scores](results.json)

## What the observer gained

| Policy | Coefficients | Mean | Fits | Three-root scans | Final scans | End to end |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,133 | 10.12 | 232 | 646 | 112 | 105/112 |
| With fit check | 1,087 | 9.71 | 345 | 516 | 112 | 112/112 |

Both returned answers for every state with zero incorrect threshold
pairs. The original policy issued 93 warnings at the first comparison.
They covered 58 of the 60 end-to-end misses of fixed width 6 at nine
primes. Asking for more coefficients repaired 53. All seven remaining
failures stopped at nine. Five accepted the width-8 retry. Two accepted
the first agreement. All seven had estimated $r$ errors larger than 9.

Permuting the same original (budget, width) assignments across the 112
states 2,000 times averaged 84.00 passes with a maximum of 94. Distributing
the same total cost across 10 and 11 primes at width 8 averaged 83.73.
Using width 8 everywhere with the policy's own allocation gave 105.
The allocation explained the advantage over these controls. No advantage
of choosing widths was observed on this score. The shuffles measure
performance on this panel. They are not independent samples of states.

| Final budget | 9 | 10 | 11 | 13 | 16 |
|---|---:|---:|---:|---:|---:|
| Original states | 45 | 19 | 43 | 5 | 0 |
| Checked states | 66 | 21 | 21 | 4 | 0 |

## Every fixed comparison

Each cell is end-to-end passes out of 112. Fixed methods always attempt
a prediction, even when the adaptive rule would request another reading.

| Prime count | Width 4 | Width 6 | Width 8 | Refit 4 | Refit 6 | Refit 8 |
|---|---:|---:|---:|---:|---:|---:|
| 9 | 41 | 52 | 60 | 66 | 92 | 107 |
| 10 | 61 | 75 | 80 | 88 | 107 | 112 |
| 11 | 104 | 112 | 112 | 104 | 112 | 112 |
| 12 | 111 | 112 | 112 | — | — | — |
| 13 | 112 | 112 | 112 | — | — | — |
| 16 | 112 | 112 | 112 | — | — | — |

The checked policy saved 33 of the 1,120 coefficients used by the
smallest tested full-pass fixed refit. It required more computation.
Its worst fourth-root error was .0299292, narrowly inside .03. The
largest wave error on the first three roots was .00000775. The two
direct integration meshes agreed within $1.67\times10^{-12}$, and the
four published controls within $4.70\times10^{-14}$. These are numerical
checks on sign-change roots, without certified completeness.

## Replay from this directory

Use Python 3, NumPy and SciPy with single-threaded numerical libraries.
The first three commands check the policy logic, matching and scoring
from saved measurements. The remaining commands repeat the calculations.
PARI/GP 2.17.3 is required for the independent reference.

    python3 -B test_adaptive.py
    python3 -B adjudicate.py match --check
    python3 -B adjudicate.py score --check
    python3 -B adaptive.py truncated --check
    python3 -B calibrated.py truncated --check
    python3 -B adaptive.py fixed --check
    python3 -B calibrated.py fixed --check
    python3 -B acquire.py wave --check
    python3 -B acquire.py reference --gp /path/to/gp --check

carrier: catalytic_tape
geometry: a shared fit can move several estimated zeros together
tape-native loop: reveal requested prefix, borrow, restore, compare, choose
repro: python3 -B adjudicate.py score --check
hardware dependency: none
