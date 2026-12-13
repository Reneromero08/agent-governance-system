# Moving the reflection sites changes which prime weights can be recovered

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit_reflect212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Eleven rounded prime weights and the modular model led to all 35
state matches, withheld fourth zeros and seven gas ratios on
$212\le r<214$. A later comparison found something different
about recovering individual prime weights. At 107, spreading
52 reflection pairs over a wider range gave 35/35 within .03.
Densifying the short range to 61 pairs gave 13/35.

![Worst errors at withheld primes and the four-state argument for three replies](COMPASS212.png)

The [original prediction](TRANSFER212.md) about one binary
question failed. The question chosen by the forecasts succeeded.
[Adding all the intermediate lengths](MESSAGES212.md) changed
the minimum number of shared replies across three bands to three.

## What was measured

In the odd level-one Maass sector of
[Hartnoll and Yang's near-singularity model](https://arxiv.org/html/2502.02661v2),
prime weights determine the local Euler factors of one state's
$L$-function. The wave and the normalized Mellin ratios give
different numerical ways to investigate it. The input includes
the model, an upper spectral limit, the search rules and eleven
prime weights through 31, rounded to integer millionths. Neither
the list of bare primes nor a finite Euler product explains
the result on its own.

The [search](t212_search.json) initially found 33/35. The frozen
[endpoint rule](t212_edges.json) resolved packets 18 and 31
with three and six extra fits, respectively. Both were admitted
to the primary test. The [account](t212_geometry.json) records
65 sweeps and 102 local fits including failed trials. Counts of
reflection pairs below refer only to the final fit and exclude
all work to find and refine its starting point.

| Registered test | Passes | Worst discrepancy |
|---|---:|---:|
| Reciprocal first-three match at .03 | 35/35 | No misidentifications |
| Withheld fourth zero within .001 on both meshes | 35/35 | $4.442\times10^{-6}$ |
| Independent 72-term comparison of the first three within .001 | 35/35 | $2.337\times10^{-5}$ |
| Seven normalized gas ratios, maximum relative error below $10^{-5}$ | 35/35 | $2.146\times10^{-7}$ |
| Direct 11-factor control on those ratios | 0/35 | $9.340\times10^{-4}$ |
| Estimated 25-factor product on those ratios | 0/35 | $6.851\times10^{-5}$ |

See the [joint score](t212_results.json) and [finite products](t212_gas_gap.json).
The 27- and 28-factor point products also passed 0/35.
The meshes disagreed by at most $7.77\times10^{-11}$ on
the zero check and $1.92\times10^{-10}$ on the ratios.
No reference fault was flagged. These are numerical cross-checks,
not independent samples of different black holes.

## Where the registered weight method missed

* Through 53 all six early quantities passed. At 59 and 61
  the registered short fit passed .001 jointly on 28/35.
  The 38-pair comparison passed 35/35 with maximum errors
  $3.64\times10^{-9}$ and $1.99\times10^{-8}$. The old
  correction at 67 passed .001 on 22/35 per reference.
* The [shared warning](t212_judge.json) at 89 fired on all 35.
  The repaired estimate at 97 passed .03 on 34/35 with worst
  error .03856. The claimed radii missed two states at 89
  and one at 97.
* The [signed correction](t212_feedback.json) put 103 within
  .03 on 33/35. It reduced mean squared error by about 55.4%,
  short of the predicted 90%. Its worst miss increased from
  .07921 to .12570. Reversing the sign multiplied mean squared
  error by about 4.39. The [coupled check](t212_joint.json)
  still rejected the shared error model for states 24 and 29.
* The [52nd reading](t212_fifth.json) inferred the sign at
  107 in 33/35 cases and landed within .10 in 12/35. It flagged
  packet 31, state 24, with an estimate of $-3.4002\pm0.8285$
  against an assumed $[-2,2]$ range. The three references give
  about $-0.86926517$. This caught the largest miss. Another 22
  errors above .10 went unflagged. The estimated intervals missed
  packets 14 and 31. Internal consistency with the prior is a
  weak test of predictive accuracy here.

## What moved the error boundary

The [joint fit](REFLECTION212.md) is a secondary experiment.
It starts from the same 46-pair precursor, fits all prime weights
through 151 and a small spectral correction together, and constructs
composites through mode 152 by the Hecke recurrence. The numerical
system applies soft penalties to the public rounding errors and
to the weights beyond 107. All four designs stayed inside the
eleven public rounding cells. The new fits use the original
prime inputs and more computation. No reference weights enter
their estimates.

For height offset $d$, the added pair uses
$u=\log(2\pi\,53/r)+d/100$ and heights $\exp(\pm u)$.
At the smaller height the turning condition $2\pi n e^{-u}=r$
gives a mode $n=53\exp(d/100)$. Moving the final offset from
57 to 75 shifts this scale from about 93.7 to 112.2. It suggests
where to look for sensitivity. It does not set a sharp limit
on the numerical fit.

| Final pairs | Largest offset | Worst error at 107 | Within .03 at 107 | Within .001 at 113 | Within .03 at 127 |
|---|---:|---:|---:|---:|---:|
| 52 original sites | 57 | .34624 | 4/35 | 0/35 | 0/35 |
| 61 denser | 57 | .09569 | 13/35 | 0/35 | 0/35 |
| 52 spread | 75 | .00002334 | 35/35 | 35/35 | 1/35 |
| 61 extended | 75 | .000000110 | 35/35 | 35/35 | 28/35 |

The [comparison](t212_reflection_grade.json) holds the estimator,
precursor and public packet fixed. Densifying helps inside the
short range. Redistributing the same number of pairs helps much
more at 107. The wide 61-pair fit agreed with every available
reference to within $1.10\times10^{-7}$ for **every prime through
107** across this panel. A wider span also changes the spacing.
These four designs do not isolate the last site alone.

After scoring through 107, I [registered four predictions](REACH212.md)
using the already frozen weights. A [new modular solve and two
projections](t212_reach.json) agreed within $8.86\times10^{-10}$.
All registered directions passed. On the wider 61-pair fit,
the worst errors were $3.31\times10^{-7}$ at 109,
$1.22\times10^{-6}$ at 113, .04521 at 127 and 1.608 at 131.
At 131 no state passed .03, though 32 signs were correct.
The test adds held-out prime targets on known states. The
[replay](REPLAY212.md) includes all counts and error thresholds.

## The four-length question

The rival is one finite product of length 11, 25, 27 or 28.
One chosen ratio must exclude every rival compatible with
the reply. The reply itself is a separate resource. Two or
three paid sites make a different test. The [frozen choices](t212_choices.json)
and [interval grades](t212_decisions.json) give the following
scores under both raw and padded target conventions.

| Information and sites | States passing |
|---|---:|
| Best fixed single site, $t=50$ | 26/35 |
| One site chosen from the packet with no reply | 34/35 |
| One site after learning whether 107 occurs | 34/35 |
| One site after learning whether there are exactly 25 factors | 35/35 |
| One site after the packet-specific binary question | 35/35 |
| Both $t=20,50$, individual exclusion criterion | 32/35 |
| Both $t=50,100$ | 34/35 |
| Frozen packet-specific pair | 35/35 |
| All three of $t=20,50,100$ | 35/35 |

All 980 cells were resolved for each target convention.
[Joint feasibility](MESSAGES212.md) can make a pair stronger
than two separate exclusions. With the original four lengths
and a shared weight vector the best fixed pair still misses
one state. With all 18 lengths and a single shared question,
the two-reply failure is structural on the pooled panel.

## Test to carry forward

On new states, freeze the three-message rule $11$–$24$, $25$,
$26$–$28$ and choose the site per reply from the predicted
wave and products alone. Compare with an agreed binary question
on the same states. For the prime weights, keep the 61-pair
count fixed and extend the last offset to 92, whose turning
scale is about 133. Test 127 and 131 while retaining all
the earlier targets. Check the omitted modes and the penalty on
higher primes before claiming an effect of placement. No
prediction about a physical singularity follows from this panel.

carrier: catalytic_tape
geometry: reflection height, state recovery and the cost of a common message
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh audit_reflect212.py --check
hardware dependency: none
