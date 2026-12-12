# When more precise roots still leave two candidates

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer_check.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a self-checking observer across a spectral band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment under a known modular model

**The frozen policy passed 120 of 122 states end to end.** At an average
of 10.47 primes it met its budget target and missed its identification
target. Fixed ten with the same fit procedure did slightly better at
lower cost. The two unassigned states illustrate a distinct limit of
matching at a fixed tolerance.

## The result as registered

The [protocol](PROTOCOL.md) was committed at e7d79a9c, [blind choices](blind.json)
at 54b298a7 and [first-three matches](matches.json) at d0004e74. The
policy came from [the 140–150 trial](../spectral_140_150/README.md).
The fit ceiling moved from 152 to 162 to include the full new band.
Running the transfer engine at its earlier ceiling reproduced all 112
previous adaptive decisions and traces. On all 122 fresh streams it
also reproduced the new choices byte for byte with every unread suffix
removed. The fourth prediction followed the stopping decision.

The first three positive roots must pair uniquely in both directions
within .03 in every coordinate. Check the predicted fourth against
direct Mellin roots at .03 after pairing. An extra wrong candidate inside
the threshold can spoil uniqueness even when no wrong match is returned.
The true-label fourth column includes unpaired states as a diagnostic.

| Rule | Prime observations | Identified | Extra candidate pairs | True-label fourth | End to end |
|---|---:|---:|---:|---:|---:|
| Adaptive | 1,277 | 120 | 1 | 122 | 120 |
| Same budgets, always width 8 | 1,277 | 120 | 1 | 122 | 120 |
| Fixed 9 | 1,098 | 108 | 1 | 107 | 104 |
| Fixed 10 | 1,220 | 121 | 0 | 122 | 121 |
| Fixed 11 | 1,342 | 120 | 1 | 122 | 120 |
| Fixed 13 | 1,586 | 120 | 2 | 122 | 120 |
| Fixed 16 | 1,952 | 120 | 2 | 122 | 120 |

The observer stopped 22 times at nine, 59 at ten, 22 at eleven and
19 at thirteen. It performed 535 fits, 543 three-root scans and 122 final
scans. Fixed ten used 244 fits and 122 final scans. Permuting the same
budgets 2,000 times at width 8 averaged 117.36 passes. 259 permutations
matched or exceeded 120. None achieved all 122 with zero extra threshold
pairs. The data do not establish a reliable cost advantage for adaptation.

The 1,537-point reconstruction of each wave used only its rounded spectral
seed. The largest discrepancy on the first three roots was .000708 or
less. All 122 passed the .001 wave check. The two direct PARI/GP meshes
agreed to within $1.12\times10^{-16}$ and the four published controls
within $4.70\times10^{-14}$. These comparisons share the same catalogue
and mathematical model. They are numerical sign scans without a proof of
zero counts. [Registered results](results.json)

## Why states 1555 and 1590 were unassigned

The independent calculation found just one pair of distinct states with
all three coordinates inside .03 of one another. Their first four
absolute differences were .017001, .016653, **.029802** and **.639609**.
Thus even exact input at these reference values would leave two compatible
first-three matches under the registered rule. This is a tolerance effect.
The two triples are distinct.

The measured maximum first-three distances are below. The rows are wave
labels and the columns are adaptive prime labels.

| Wave | 1555 | 1590 |
|---|---:|---:|
| 1555 | .004233 | .029957 |
| 1590 | .033779 | .000154 |

Every correct pair passed the threshold, including both diagonal cells.
The upper-right cell also passed. The row and column uniqueness rule
therefore withheld both. At 16 primes both off-diagonal cells passed.
The fourth-root error on known labels fell to .0000012 or less there.

### Exploratory match after scoring

I replayed the same predictions with prime columns scrambled. Accept
only a unique nearest neighbor in each direction, still within .03.
The rule sees three roots per candidate. The fourth stays outside the
matching computation. The adaptive estimates, fixed 11, 13 and 16 all
gave **122/122** with no incorrect assignment and all fourth roots
within tolerance. Fixed ten still gave 121/122. This alternative was
selected after seeing the registered miss. Its result needs an untouched
panel. [Diagnostic code](ambiguity.py) · [All pair counts](ambiguity.json)

## Replay

Use Python 3 with NumPy and SciPy and single-threaded numerical libraries.
From this directory the first three commands replay the scoring from
recorded observations. The last four recompute the numerical views.
The final command requires PARI/GP 2.17.3.

    python3 -B transfer_check.py match --check
    python3 -B transfer_check.py score --check
    python3 -B ambiguity.py --check
    python3 -B transfer_policy.py truncated --check
    python3 -B transfer_policy.py fixed --check
    python3 -B cohort_check.py wave --check
    python3 -B cohort_check.py reference --gp /path/to/gp --check

carrier: catalytic_tape
geometry: decide between nearby triples using a fixed numerical tolerance
tape-native loop: acquire a prefix, restore, check the fit, freeze, compare
repro: python3 -B transfer_check.py score --check
hardware dependency: none
