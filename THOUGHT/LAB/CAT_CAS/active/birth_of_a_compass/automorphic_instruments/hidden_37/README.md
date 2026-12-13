# How well can eleven prime weights predict the twelfth?

The [rule learned at 31](../spectral_170_178/README.md) transferred
to 37 with a qualification. It located a useful region. The exact
turning point missed the registered target in two bands. A nearby
point, chosen as a control before running the experiment, gave a
better estimate on 468 of 469 published states.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict where an unseen prime weight affects a modular wave
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates a missing Hecke coefficient and identifies individual states

## What we hid

In [Hartnoll and Yang's model](https://arxiv.org/abs/2502.02661) of a
spacelike singularity, the same state has prime weights and a wave
whose nodes in the dilatation basis correspond to critical-line
zeros. We hid the **state-dependent Hecke coefficient at 37**. The
arithmetic reader received eleven labeled numbers, the coefficients
at 2 through 31. It estimated the spectral parameter r itself.

We graded three questions separately.

1. Is the estimated coefficient within .01 of its hidden value?
2. Do the first three predicted positive zeros identify the right wave?
   The largest coordinate difference must be at most .03. Each reader
   must pick the other as its unique closest partner.
3. Is the predicted fourth zero within .03 of a separate direct
   Mellin calculation for that state?

The last two questions together are the earlier end-to-end test.
This experiment shows why the first question matters on its own.

## The frozen prediction

The [protocol](PROTOCOL.md) preceded both fitting and the search
for new states. The coefficient target was at least 95% in **every**
band and smaller mean absolute error than the fixed pair and both
neighboring prime placements. The node target was a correct identity
and fourth prediction on every row. Both targets failed in the
new band. The first target also failed at 140 to 150.

| Band | States | At 37 within .01 | .02 inward | .02 outward | ID and fourth at 37 | All three at 37 |
|---|---:|---:|---:|---:|---:|---:|
| 140 to 150 | 112 | 100 | 112 | 46 | 112 | 100 |
| 150 to 160 | 122 | 122 | 122 | 60 | 122 | 122 |
| 160 to 170 | 126 | 126 | 126 | 81 | 126 | 126 |
| 170 to 178 | 109 | 109 | 109 | 91 | 109 | 109 |
| **Published panels** | **469** | **457** | **469** | **278** | **469** | **457** |
| **New numerical panel, 178 to 180** | **28** | **25** | **25** | **19** | **25** | **25** |

The four published panels come from the [LMFDB data](https://zenodo.org/records/15490636)
and were used in the earlier work on 31. This is a prospective
change of hidden coordinate on familiar states. The 28 additional
states are new numerical candidates satisfying two grids of modular
equations and Hecke checks. They have no external certification or
completeness guarantee. No row was discarded. [All scores and misses](results.json)

## How much did the location matter?

The paired heights are exp(+u) and exp(-u). The turning-point rule
puts the lower height where the Bessel argument equals the fitted r,
so u = log(2 pi 37 / fitted r). Inward means subtracting .02 from u.
The other seven sites, eleven measured weights and fitted r stay fixed.

| Where to check reflection | Published coefficients within .01 | Mean absolute error |
|---|---:|---:|
| Fixed u = .08 | 0/469 | 1.946957 |
| Placement for 31 | 11/469 | .724784 |
| .02 inward from 37 | 469/469 | .001253 |
| Placement for 37 | 457/469 | .003212 |
| .02 outward from 37 | 278/469 | .009527 |
| Placement for 41 | 4/469 | 1.082825 |

At 37 all 469 signs were right. The twelve misses had errors between
.010004 and .012466. Moving inward cut the worst error to .005351
or less. These comparisons locate a useful region around the predicted
point. We did not optimize over all possible placements.

**A correct fourth zero does not certify recovery of 37.** Setting the
unknown coefficient to zero at the same fitted r passed the identity
and fourth tests on all 469 published states. Only 2 of those guesses
were within .01 of the actual coefficient. Estimating 37 reduced the
worst fourth error from .021274 to .004798 on those panels. Both
values already satisfy the .03 cutoff.

## Why 41 matters

The fit has one free coefficient. The next omitted mode, 41, can
contribute to the same reflection mismatch. Part of its effect then
gets attributed to 37. After unblinding, we compared the signed error
with the contribution calculated from the actual weight at 41.
For the published states this calculation put 11 of the 12 misses
over .01, with no false positives. The mean absolute unexplained
error was .00006046, compared with .003212 before accounting for 41.
Including 43 left .00000328. These are diagnostics using the answers.
The Compass did not receive those weights.

For example, state **1238** has weight **.650962**. At the turning
point the fit gave .663428, an error of +.012466. Mode 41 contributes
about +.012321 and 43 about +.000147 in the diagnostic. Moving the
pair inward gave .656313 using just the original eleven inputs.
[Diagnostic plan](DIAGNOSTIC.md) · [Calculation and limitations](AUDIT.md)

## Why the new panel lost three cases

Three fits triggered the reflection warning before any wave matching
or answer check. The original search evaluated the endpoints of the
radius grid and refined only interior minima. All three affected
states lie within .106 of its ceiling of 180. Even supplying the
true weight at 37 left the original run at 25/28.

We [specified a separate check](ENDPOINTS.md) after those warnings
and before scoring. For any flagged stream we refined the first and
last grid cells and kept the best fit. At the original 37 placement
this recovered **28/28** on all three tests. The worst coefficient
error was .003553 or less. It made no change to the published panels.

Finally we [replayed both changes together](combined.json) after
seeing the results. Inward placement and endpoint refinement passed
all three tests on **469/469 published states** and **28/28 new
candidates**. This combination needs a fresh test. The earlier
registered result remains 457/469 and 25/28.

These are numerical statements about an assumed model. They provide
no observational evidence about the interior of a black hole. The
next open question is whether the spacing to the next omitted prime
can choose the offset before the next hidden coefficient is known.

[Reproduction, provenance and controls](AUDIT.md) · [Independent scoring](verify37.py)

carrier: catalytic_tape
geometry: paired heights at a predicted Bessel turning point
tape-native loop: borrow, restore, fit on eleven weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
