# A shorter product recovered one more set of accurate weights

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The joint prediction improved. The coverage prediction failed.**
Of 34 admissions in the 216–218 band, the preregistered search
returned 32 forecasts. All 32 passed the wave tests. Only six of
those states had any passing finite prime product on the menu.
Choosing a shorter product when the wave allowed it kept all six
gas successes and raised successes with accurate weights from
four to five. The two uncertainty rules tied on the output.
[One packet](PIVOT_RESULT216.md) explains why six was too much
to ask of this menu.

## Two readings of one state

In the [Hartnoll–Yang model](https://arxiv.org/html/2502.02661v2),
an odd level-one Maass state supplies both prime weights and a
wave. The Compass knows the model, a ceiling of 218 and eleven
weights through 31 rounded to integer millionths. It searches
from 8 without a label, a band floor or another packet's fit.

* The critical-line test matches the first three positive zeros
  reciprocally at .03. It then requires a resolved count and a
  fourth zero within .001 on each of two direct integration meshes.
* The gas test uses seven ratios $L(s)/L(2.5)$ at $3.5$, $4.5$
  and $2.5+it$ for $t=1,5,20,50,100$. Each relative error must
  be **strictly below 10 parts per million** on both meshes.
  These points lie in the convergent half-plane. A finite product
  is never asked to generate the critical-line zeros.
* For a joint product success every hidden weight from 37 up to
  the chosen prime must also be within .03 of every comparison.
  A separate check scores the whole fitted representation up to
  163. The wave can still use a longer fit to make its choice.

The [registration](TRANSFER216.md) preceded panel generation.
All original and queue forecasts and both policies were fixed
before the comparison waves. See the [chronology and replay](REPLAY216.md).
This is a numerical calibration of a model. There are no
observational data from a black hole in the experiment.

## What the search recovered

The first matrix search admitted 34 candidates and the second
admitted 33. They paired on 33. A scalar check admitted 34 of
35 minima, supplying one extra state to the paired catalogue.
There were no flags. We kept the full union. The registered
catalogue test **failed**. The later [diagnostic](EDGE_RESULT216.md)
explains why the second grid could accept the missing state.

The .020 sweep raised 32 alarms and the .010 sweep left 14.
Following edge alarms recovered ten. The [queue](t216_queue.json)
tried 55 further candidates at a cost of 103 more fits. Fine
ranks 9 and 16 recovered packets 23 and 31. Packets 12 and 26
still had no answer. A [supplemental curvature test](JUMP216.md)
spent one more fit per remaining packet. It was designed after
seeing the failure logs and receives no primary credit.

| Result on 34 admissions | Initial with edges | Registered with queue | Plus curvature |
|---|---:|---:|---:|
| Search fits charged | 232 | 335 | 337 |
| Forecasts emitted | 30 | 32 | 34 |
| Correct match, count and fourth | 30 | 32 | 34 |
| Also passed the dense wave gas test | 30 | 32 | 34 |
| Also accurate on all 26 hidden weights through 157 | 30 | 32 | 34 |
| Also below .25 ppm with the corrected sparse wave | 30 | 32 | 34 |
| Accurate on the entire fit through 163 | 0 | 0 | 0 |

All 832 primary weight estimates through 157 met .03.
The worst error was below .02071. Every primary estimate at
163 missed, with worst error about .45242. The prediction of
accuracy through 157 across **all admissions** failed on the
two abstentions. The largest primary fourth-zero error was
below .00004834. The [wave audit](t216_results.json) resolved
419 zeros in 1,852 leaves, or 445 in 1,963 with curvature.
No reference fault was identified. Catalogue coverage and
reference agreement are distinct tests.

## What the prime correction bought

A 47-term reconstruction sampled at 191 or 192 heights puts a
second frequency into the $t=100$ reading. The period is $r+103$.
Estimating the folded contribution with weights through 157
and subtracting it reduced the largest error there by a factor
of about **22,260**. The best common product cutoff passed on
four states. The corrected sparse guide chose a passing product
on every one of the six states with a passing option.

| Guide on 32 forecasts | Worst at 100, ppm | Worst of seven, ppm | Chosen products passing |
|---|---:|---:|---:|
| Corrected through 157 | .011152 | .012243 | 6 |
| No correction | 248.235 | 248.235 | 3 |
| Reversed sign | 496.464 | 496.464 | 3 |
| Unit correction | 119.643 | 119.643 | 2 |
| Correction through 31 | .094627 | .094627 | 6 |
| Dense | .921490 | .921490 | 6 |
| Stride 5 | .010500 | .012245 | 6 |
| Stride 6 | 500424 | 500424 | 2 |
| Stride 7 | 680467 | 680467 | 1 |

All 32 raw, reverse and stride-6 forecasts missed the 10 ppm
test at 100. The unit control missed 31. Stride 7 failed at
both 50 and 100 for every forecast. The shorter correction also
preserved the six choices by score. More accurate readings did
not buy extra successes here.

The [fivefold diagnostic](t216_fold.json) closed to within
$2.925\times10^{-12}$. The largest relative error in estimating
the measured harmonic was below 22.305 ppm of that harmonic.
The [conditional budget](FOLD214.md) chose among cutoffs from
47 through 103. The worst charge was below .249 ppm and the
largest measured corrected error at the chosen cutoff was
below .024 ppm. Every selected cutoff met its component bounds
on the 32 emitted primary forecasts. This diagnostic leaves
the through-157 guide unchanged.

## Accuracy of the answer and of its ingredients

For endpoints 109, 113, 127, 131, 137, 139, 149, 151, 157,
163 the counts of passing products were respectively
**0, 1, 0, 1, 1, 4, 3, 3, 3, 4**. Several belong to the same
packet. The baseline minimizes the worst discrepancy from the
guide. The [prefix rule](SafePrefix.lean) takes the earlier of
that choice and the shortest product guaranteed to pass over
the uncertainty disks. It keeps the baseline when no such
product exists. Guaranteeing gas success is conditional on the
disks covering the true readings. Weight accuracy is measured
separately.

| Policy | Gas / admitted | Gas / emitted | Joint / admitted | Joint / emitted | Gas passes certified by that rule |
|---|---:|---:|---:|---:|---:|
| Baseline | 6/34 | 6/32 | 4/34 | 4/32 | — |
| Uniform disks | 6/34 | 6/32 | 5/34 | 5/32 | 5 |
| Site-dependent disks | 6/34 | 6/32 | 5/34 | 5/32 | 6 |
| Best achievable on this menu, using answers | 6/34 | 6/32 | 5/34 | 5/32 | — |

The initial 30 and augmented 34 gave the same raw counts.
Requiring the full fit through 163 gives zero joint successes.
Both policies changed the same four outputs. All four changes
**increased** the measured worst gas error. Packet 10 gained
the one extra joint success by dropping the inaccurate 163 term.
Packets 18 and 32 kept 157 and 163 respectively.

| Packet | Baseline → selected prime | Worst ppm before | Worst ppm after |
|---|---|---:|---:|
| 0 | 149 → 139 | 8.288401 | 8.962437 |
| 10 | 163 → 139 | 8.319597 | 9.205057 |
| 19 | 131 → 113 | 8.342489 | 8.868107 |
| 24 | 149 → 139 | 8.739988 | 8.898229 |

The uniform rule used .25 ppm relative to the target. It left
55 individual tests open and three products undecided. On
packet 19 both 109 and 127 failed when measured. On packet 32
the 163 product passed on both meshes. Only that last menu was
undecided. The site rule used .05 ppm relative to the guide
on the first six sites and the saved $b_{157}$ on the seventh.
It left 13 individual tests open and resolved all products.
Both rules excluded all 26 impossible menus. Both premises held
with zero incorrect inclusions or exclusions. The [full ledger](t216_judgment.json)
lists every open cell, selected product and measured outcome.

## A failed attempt to improve the instrument

The [placement experiment](MOVE216.md) held 35 pairs fixed
and moved 26, taking the endpoint from 1.08 to 1.16 with the
same 61 pairs and 224 modes. The nominal reach $53e^{1.16}$
exceeds 169. It failed to guarantee accuracy at 163. With
the same sparse guide, 8 of 32 primary estimates at 163 now
met .03, or 10 of 34 including the supplements. The worst error
fell to .18523 or less. The sensitivity test declined to
certify any of them. No fits were invalid.

The [intervention](t216_moved.json) cost one gas pass, on
packet 32. The site policy ended at five gas and five joint
successes. Changing only the last weight lost the same gas
pass as changing the entire fit. The following
[interval calculation](PIVOT_RESULT216.md) measures the minimum
error needed for a pass and identifies a single recorded prime
that rules out the whole menu under fixed target assumptions.

carrier: catalytic_tape
geometry: prediction of global readings versus recovery of the weights used in them
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh grade216.py --check
hardware dependency: none
