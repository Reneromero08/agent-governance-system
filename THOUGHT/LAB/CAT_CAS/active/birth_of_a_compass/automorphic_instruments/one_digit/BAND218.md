# What eleven prime weights recover on 218–220

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade218.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Eleven rounded prime weights identified all 35 admitted
states.** Both one-call methods located the last missing
state. All 35 fourth zeros passed after the assignment was
locked. The same fits recovered all 910 hidden weights
through 157, then missed 32 of 35 at 163. A correct wave
prediction and an accurate list of prime weights are
different tests.

This is a [registered numerical experiment](TRANSFER218.md)
on odd level-one Maass forms. The observer knows the model,
the search range 8–220 and the eleven weights through 31 in
integer millionths. The [packets](t218_eleven.json) are
shuffled. No band floor, reference answers, other packet's
fit or state identities enter the observer. It uses modular
constraints and a reconstructed wave. A short finite Euler
product by itself does not locate the critical-line zeros.

### Search and held-out results

The two matrix projections proposed 80 and 74 candidates,
respectively. Each admitted 35. All paired without flags.
No transfer from an unpaired first projection was needed.
The original scalar test admitted 32 of 33 minima, all
among those 35. The inherited coverage criterion passed.
**Literal catalogue equality failed** because the scalar
algorithm missed three. A [separate diagnostic](PHASE_RESULT218.md)
recovered all three using more samples and narrower windows.
The original scores retain the discrepancy. None of these
methods establishes spectral completeness.

The [initial search](t218_search.json) took 232 fits. The
[edge continuation](t218_edges.json) spent another 47. The
[queue](t218_queue.json) tried 30 candidates at a further cost
of 46 fits. The remaining packet was 6. Each added arm began
from the same queue and spent exactly one additional fit.

| Quantity | Initial plus edges | Queue | Midpoint, primary | Vertex, control |
|---|---:|---:|---:|---:|
| Local fits | 279 | 325 | 326 | 326 |
| Local evaluations | 9,557 | 11,215 | 11,245 | 11,246 |
| Emitted | 31 | 34 | 35 | 35 |
| Correct match, count and fourth | 31 | 34 | 35 | 35 |
| Also passes dense gas | 31 | 34 | 35 | 35 |
| All hidden weights through 157 within .03 | 31 | 34 | 35 | 35 |
| Corrected wave within 0.25 ppm | 31 | 34 | 35 | 35 |

Denominators are 35 for the full score and the emitted
row for the conditional score. All emitted forecasts
passed these tests. The initial abstentions were 6, 8, 12
and 25. Additional fine ranks 10, 11 and 10 recovered 8,
12 and 25. No comparison faults, unresolved counts, lost
assignments or accepted wrong identities were found.

The last packet had one eligible nine-fit path. The
[interval rule](EdgeGuard.lean) placed its location between
219.12942564 and 219.13287361. Both independent location
estimates lay inside. The smallest required normalized
quadratic discrepancy was about .003521 on either grid,
below the .025 allowance. This checks compatibility with
the bound on this path. It gives no general guarantee that
a fitted defect is quadratic.

| Proposal on packet 6 | Center | Maximum initial distance | Maximum fitted distance |
|---|---:|---:|---:|
| Midpoint | 219.131149625 | 0.00040944 | 0.00016563 |
| Vertex | 219.130977226 | 0.00023704 | 0.00016571 |

The vertex started closer. Both added the same match to
state index 19. Neither method has a demonstrated recovery
advantage on this one case.

### Wave and coefficient checks

The [primary match](t218_midpoint_matches.json) used only
the first three positive zeros, with reciprocal nearest
neighbors and maximum difference at most .03. Exactly 35
of 1,225 distances were eligible. The largest accepted
distance was .000087354 and the smallest excluded distance
was .084309058. The count procedure used 2,042 leaves,
with no unsettled state. The [held-out fourth](t218_midpoint_fourths.json)
had maximum error .000159951, rounded up, against the two
[direct meshes](t218_direct.json). Both passed the .001
threshold. The independently computed fourth zeros on
packet 6 were near 3.466192229. The forecast was 3.466181818.

The [reference weights](t218_weights.json) use the two
early grids through 47 and a 232-mode solve plus two sine
projections above 47. All 26 hidden weights from 37 through
157 on every packet were within .03 of every comparison.
The maximum error was .018836, rounded up, at 157. At 163
only packets 15, 16 and 33 passed. The largest error was
.415849, rounded up. The data establish a sharp change on
this panel at this budget. They give no universal prime
boundary.

For the gas test the targets are $L(s)/L(2.5)$ at real
$s=3.5,4.5$ and $s=2.5+it$ with $t=1,5,20,50,100$.
All seven relative errors must be strictly below 10 ppm
on **both** meshes. These are in the convergent half-plane.
The critical-line prediction was tested separately.

| Reconstruction | Passing states | Worst error in ppm, approximately |
|---|---:|---:|
| Dense | 35 | 2.55661 |
| Corrected through 157 | 35 | 0.01844 |
| Uncorrected | 0 | 324.48107 |
| Reverse sign | 0 | 648.96965 |
| Short correction through 31 | 35 | 0.11893 |
| Unit control | 2 | 155.40661 |
| Stride 5 | 35 | 0.01724 |
| Stride 6 | 0 | 548573.74 |
| Stride 7 | 0 | 694586.62 |

The raw and stride controls failed at the predicted sites.
The uncorrected wave lost only $t=100$ on all 35. The
unit control lost this site on 33. Stride 6 lost it on
all 35 and stride 7 lost $t=50$ as well. Stride 5 achieved
a smaller maximum error than the primary using 205 heights.
The primary used 192 heights on 11 packets and 193 on 24.
It exceeded the inherited 192-height control on those 24.
The current registration fixed the period, with no new
192-height cap. The adaptive grid used 6,744 heights and
316,968 entries. The [finer diagnostic](t218_fold.json)
found no failure of the selected conditional charge. It
did not alter the predictions.

### Which product did the reader choose?

The ten ordinary products stop at 109, 113, 127, 131, 137,
139, 149, 151, 157 or 163. Their individual gas pass counts
were 0, 1, 1, 2, 1, 3, 5, 5, 7 and 11. The union covered
13 packets. A joint pass additionally requires every hidden
weight **used by that product** to be within .03 of all
numerical comparisons. Only eight packets could pass jointly
on this menu. Requiring the entire fit through 163 to be
accurate left two gas successes, packets 16 and 33.

The baseline chooses the product closest to the corrected
wave. The uniform and site rules can choose shorter products
whose gas passes follow from the uncertainty disks. The
selective rule changes only a baseline ending at 163. Among
safe earlier alternatives it chooses the closest to the
guide. The [frozen decisions](t218_strategy.json) precede
the reference comparisons.

| Cohort | Emitted / admitted | Gas, all rules | Baseline joint | Uniform joint | Site joint | Selective joint | Best possible joint |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial plus edges | 31 / 35 | 11 | 4 | 6 | 6 | 6 | 6 |
| Queue | 34 / 35 | 13 | 5 | 8 | 8 | 8 | 8 |
| Midpoint | 35 / 35 | 13 | 5 | 8 | 8 | 8 | 8 |
| Vertex | 35 / 35 | 13 | 5 | 8 | 8 | 8 | 8 |

All four methods kept every gas success. The selective
rule improved the joint score on packets 13, 24 and 25.
Compared with the site rule it avoided three increases
in numerical gas error. **Every** switch in the table
increased that error from the baseline, even when it
made the weights accurate. The full reconstruction cost
remained the same.

| Packet | Baseline endpoint | Earliest safe site endpoint | Selective endpoint | Worst gas error in ppm, baseline to selective |
|---:|---:|---:|---:|---:|
| 2 | 157 | 149 | 157 | 7.2575 to 7.2575 |
| 13 | 163 | 139 | 149 | 9.0447 to 9.3969 |
| 16 | 163 | 157 | 157 | 7.6742 to 8.3055 |
| 21 | 139 | 131 | 139 | 7.1733 to 7.1733 |
| 24 | 163 | 149 | 157 | 8.5955 to 9.1558 |
| 25 | 163 | 149 | 157 | 8.9523 to 9.0226 |
| 33 | 139 | 113 | 139 | 8.9858 to 8.9858 |

The uniform rule also switched seven times, choosing 149
instead of 139 on packet 13. The [known loss condition](SELECTIVE218.md)
could have applied on 2, 21 and 33, but the retained
baselines were all confirmed gas successes. The selective
rule tied both shortening rules and achieved the registered
strict reduction from seven increases to four. This is a
within-panel comparison. A counterexample to universal
equivalence remains valid.

### Open calls and mistakes

All measured radius premises held on both meshes. The
site-dependent disks found 13 passing menus and excluded 22
with no incorrect inclusion or exclusion. The uniform disks
certified 12 passes and 21 exclusions, leaving a real pass
on 22 and a failure on 27 unresolved. At the level of
individual products the unresolved calls were as follows.

* Site-dependent disks left 139 and 151 open on packet 3.
  Both failed. There were 20 open site comparisons.
* Uniform disks left 139, 149, 151 and 157 open on 3,
  139 on 13, 16 and 27, 163 on 22, and 151 and 157 on 33.
  The products at 139 on 13 and 163 on 22 passed. There
  were 57 open site comparisons.

No definite product or individual site call was wrong.
Individual cells, scores, decisions on all four arms and
costs are in the [reconciliation](t218_results.json) and
[policy audit](t218_judgment.json). See the
[verification record](t218_proofs.json) and
[reproduction instructions](REPLAY218.md).

### What changes if one weight is free?

Five packets passed only at 163 with the unchanged weights.
The [intervention study](INTERVENTION218.md) checks which
successes required a weight error, whether the 216–218
pivotal-prime result recurs and whether a change to the
last weight can repair a failed gas product. The
[disclosure analysis](DISCLOSURE218.md) finds the exact
reading sets that settle three open decisions. These
diagnostics do not alter the registered score above.

These computations study the mathematical model relating
prime data, a normalized automorphic L-function and its
wave representation. They do not measure a black hole
or decide a metaphysical claim.

carrier: catalytic_tape
geometry: separate tests of identity, gas accuracy and accuracy of each hidden weight
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh grade218.py --check
hardware dependency: none
