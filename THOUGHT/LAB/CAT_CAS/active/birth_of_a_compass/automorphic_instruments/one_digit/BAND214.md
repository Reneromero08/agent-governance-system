# The primes repaired a sparse wave. The wave then chose where to stop.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**33 of 34 states passed the original joint test.** The search
abstained once. [A separate continuation](QUEUE214.md) recovered
that state. All 34 passed with the continuation included. The
stronger prediction of perfect coverage on the first run failed.

On the 33 emitted forecasts the Compass needed 190 or 191 heights
to guide a product choice. A prime correction reduced the largest
error at $t=100$ from 205.35 to 0.009441 parts per million (ppm).
The corrected wave picked a successful product in all 15 cases
where one of ten candidates could pass. The best common cutoff
passed 12. One of those 15 successes [required an inaccurate
weight](COMPENSATION214.md) with the preceding weights held fixed.
A [retrospective rule](COMPENSATION214.md#a-rule-that-changes-what-we-choose)
kept all 15 gas passes while increasing the number that also
used accurate weights from 10 to 13.

![The drop in final-site error and the two decisions formerly left open](BAND214.png)

## What the two readings have in common

Use odd level-one Maass states in the
[Hartnoll–Yang model](https://arxiv.org/html/2502.02661v2).
A state gives weights to a common list of primes. A related
wave determines a normalized transform. In this test the
observable is a set of seven ratios $L(s)/L(2.5)$ with
$s=3.5,4.5$ and $2.5+it$ for $t=1,5,20,50,100$.
These readings are in the convergent half-plane. The separate
zero test uses the reconstructed wave on the critical line.

Each packet supplies eleven weights through 31 rounded to
millionths. Both instruments know the modular model and the
upper spectral limit 216. The observer gets neither the floor
214 nor the state label. The [protocol](TRANSFER214.md) preceded
the panel. The [forecasts](t214_sparse.json), [choices](t214_selection.json)
and [supplement](t214_queue.json) preceded the comparison
calculations. See the [replay and evidence order](REPLAY214.md).

## The original test and its one abstention

Both matrix searches found 34 candidates. The scalar check
accepted 34 of 35 minima and covered the union without flags.
The 34 admissions are a numerical panel, with no proof of
spectral completeness. The first sweep left 29 alarms and the
second left eight. Ten more fits recovered seven by following
the edge of a search interval. Packet 24 failed the Hecke check
on all eight attempted fine candidates. The later search tried
ranks 9 through 13 on the retained list, spent six more local
fits and accepted rank 13. It did not repeat a sweep.

| Requirement | Original | Including continuation |
|---|---:|---:|
| Emitted a forecast | 33/34 | 34/34 |
| Correct reciprocal triple at .03, resolved count, fourth zero within .001 on both meshes | 33/34 | 34/34 |
| Also passed the original dense gas test below 10 ppm | 33/34 | 34/34 |
| All 26 hidden weights from 37 through 157 within .03 | 33/34 | 34/34 |
| Weight at 163 within .03 | 5/34 | 6/34 |
| Corrected sparse wave within 0.25 ppm at all seven sites | 33/34 | 34/34 |
| All requirements except the deliberately probed 163 weight | 33/34 | 34/34 |

There were no wrong matches, unresolved submitted counts or
reference faults. The original count audit checked 431 zeros
in 1,876 leaves of the reconstructed signals. The worst fourth
error was below $1.493\times10^{-5}$. Packet 24, catalogue
index 32, passed both fourth checks within $1.204\times10^{-5}$
and all gas readings within 0.01058 ppm in the continuation.
Packet numbers start at zero. Catalogue indices start at one.

The previous [placement result](PLACEMENT212.md) transferred.
The 61-pair fit used 224 modes after the 46-pair initialization.
On every emitted forecast, .001 sufficed through 149 and .03
through 157. The maximum error at 157 was 0.018762 rounded up.
At 163 there were 28 misses, the largest 0.407561 rounded up.
This is the reach of one instrument on these states.

## Which frequency went missing?

On a grid $u=nh$, the phases of $s$ and $s-i\,2\pi/h$ agree.
Sampling with $2\pi/h=r+103$ moves the first negative copy
of $t=100$ to $-r-3$. The model can estimate that unwanted
contribution using an Euler product evaluated at the shifted
frequency. Subtract it **only at 100**. The sign, the
normalization and the role of the prime weights all matter.

| Forecast or control | Worst final error in ppm | Worst of all seven in ppm | Successful product choices |
|---|---:|---:|---:|
| Sparse, no correction | 205.355 | 205.355 | 5 |
| Add the predicted term | 410.708 | 410.708 | 5 |
| Subtract the gamma ratio alone | 57.482 | 57.482 | 9 |
| Subtract using refitted weights through 31 | 0.107146 | 0.107146 | 15 |
| Subtract using refitted weights through 157 | 0.009441 | 0.010698 | 15 |
| Stride 5 with the same refit, 205 heights | 0.007962 | 0.010693 | 15 |
| Original dense signal, 1,025 heights | 0.507444 | 0.507444 | 15 |

Errors are maxima on the 33 emitted packets and both meshes,
rounded up. The 157 correction beat no correction, sign reversal,
the gamma-only correction and the original dense signal at the
last site on 33/33. It beat the 31 correction on 32/33. On packet
25 the shorter correction won, 0.00458 versus 0.00505 ppm.
**Through 31 was already sufficient for this tolerance.** The
ratio of the raw to corrected worst errors was 21,751.6.
The dense signal uses a different fit and quantization. Its
comparison cannot establish an advantage for coarse sampling.

Stride 5 lost no sites at 10 ppm. Stride 6 (171 heights) lost
only 100. Stride 7 (147 heights) lost 50 and 100. The predicted
condition $2\pi/h-|t|<r$ got all three stride controls right on
each emitted packet. It describes those large losses. The adaptive
grid sits three units outside that boundary and still loses the
last site before correction. The inequality is insufficient as
a general accuracy guarantee.

The adaptive evaluation cost 6,282 heights and 295,254 kernel
entries across the original forecasts, 18.57% of the corresponding
dense height count. The simpler 205-height control also passed
without any correction. Relative to that control, the adaptive
rule saved only 14 or 15 heights per forecast. The full experiment
also computed the dense signal for zeros, every control, the
search, the fits and ten products. No overall speedup was measured.

## Did the product actually estimate the folded contribution?

The [second protocol](FOLD214.md) used the sizes of the saved
forecasts before the direct errors were opened. On an extra
fivefold grid, summing the five shifted Mellin moments exactly
filters out every sample except the ones on the original grid.
The [numerical decomposition](t214_fold.json) closed within
$4.19\times10^{-12}$ relative error. The 157 estimate differed
from the measured first negative copy by at most 23.43 ppm of
that copy. The copy itself was only about 124–206 ppm of the
raw reading. This explains how a comparatively imprecise
component can support a much more precise answer.

The [conditional budget](t214_budget.json) charged separately
for the fitted prefix, the omitted factors and all remaining
error. It chose cutoffs 61–89. Its largest predicted bound was
0.24948 ppm. The largest measured final error was 0.01902 ppm.
Both component premises held against the finer grid and both
direct meshes. The bound at 31 was inconclusive in **every**
case, even though that correction always passed. These are
sufficient budgets. They do not establish a minimum. The
coefficient envelope and the relationship of the finite
harmonic to an infinite product remain assumptions.

## What did the wave let the observer decide?

No product of the eleven raw readings passed. For the refitted
prefixes, the best common endpoint was 163. The following are
counts on the 33 original forecasts.

| Last prime | 109 | 113 | 127 | 131 | 137 | 139 | 149 | 151 | 157 | 163 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Passed below 10 ppm on all sites and both meshes | 0 | 3 | 1 | 2 | 2 | 4 | 7 | 7 | 10 | 12 |

The corrected wave added packets 19, 28 and 32 by choosing
151, 131 and 151 respectively, matching the per-packet oracle
on this menu. The wave used the fit through 157 to choose even
a shorter product. Choosing a cutoff does not save input primes.

The original quarter-ppm allowance decided 14 passes and 17
exclusions with no mistakes. Two cases remained open. That
is 31/34 decisive correct answers, above the registered 90%.
The one-ppm allowance settled 27/34. The subsequent
[disk test](DISC214.md) found explicit opposite answers inside
the quarter-ppm allowance on packets 8 and 33. Their largest
discrepancies were at 50 and 20, respectively. Giving the first
six sites 0.05 ppm each and the last its conditional radius
settled all 33 emitted cases. The relative radii are scaled
to the guide in this follow-up. Both meshes lay inside every
disk. The new rule excluded all ten on packet 8 and accepted
163 on 33. The supplement added one correct exclusion.

The [detailed scores](t214_results.json) and [diagnostics](t214_diagnostic.json)
distinguish predicted success, certified exclusion conditional
on the radii, and comparison accuracy. The witnesses are
possible readings under independent disk uncertainty. They
need not come from a Maass state. This is a model calculation
without observational black-hole data. The next test is whether
these site-specific radii remain valid before seeing any new
band, especially on packets near the decision boundary.

carrier: catalytic_tape
geometry: a folded Mellin frequency, a controlled correction and seven target disks
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh grade214.py --check
hardware dependency: none
