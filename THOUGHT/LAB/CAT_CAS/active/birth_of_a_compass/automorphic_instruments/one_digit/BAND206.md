# What can eleven rounded prime weights identify in 206–208?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score206.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

All 33 admitted states passed the blind triple match, independent
fourth zero and seven conformal gas ratios on both integration
meshes. The same inputs recovered the previously unobserved
weight at prime 67 to .001 for all 33 after correcting for the
effect of 71. The reader made fewer definite forecasts of its
own errors than predicted.

This is a finite numerical experiment in
[Hartnoll and Yang's near-singularity model](https://arxiv.org/html/2502.02661v2).
The inputs are the state-dependent Hecke weights of odd level-one
Maass forms, supplied to six decimals on the primes through 31.
The model, normalization, modular reflection equations and
spectral ceiling are known to the estimator. This is evidence
about recovery within that family. It establishes neither catalogue
completeness nor a claim about observational black holes.

## What the reader was allowed to see

The [registration](TRANSFER206.md) at `24a01f06` preceded the
panel. The two projected matrix searches admitted 33 states each.
They agreed, covered the 29 scalar admissions from 30 scalar
minima and raised no [survey flags](t206_survey.json). There
was no filter based on reconstruction success.

The [reader](search206.py) at `9c8a3808` had the shuffled packets
and a ceiling of 208. It searched from 8. The first sweep used
.020 spacing. Thirteen packets triggered a .010 sweep. Eleven
then passed on the first candidate. Packets 16 and 23 (zero-based)
needed the second distinct candidate. There were 46 sweeps and
48 local trials with no abstentions. [The full log](t206_search.json)
is in `c4bbf211`. The [cost account](t206_geometry.json) includes
the unsuccessful attempts.

The 33 [forecasts](t206_predictions.json) at `36c0adb2` came
before the comparison grids and independent wave triples. We
committed [matches](t206_matches.json) at `fb4853bf` before
computing fourth roots and direct integrations. The later
[extension](EXTENSION73.md) uses new targets on this same panel.

## Prime weights, nodes and gas

For the wave reconstruction the estimated spectral parameter
comes from the 30-pair fit. The prime inputs remain the original
eleven. Higher weights are separately scored targets. The
reference integrals use the independent catalogue's first 47
Fourier coefficients and spectral parameter, with PARI/GP
K-Bessel evaluations and two Gaussian quadratures. The
[gas test](GAS196.md) uses seven ratios normalized at 5/2.

| Test | Passed | Largest observed error or gap |
|---|---:|---:|
| Reciprocal unique match on three roots, .03 | 33/33 | 33 correct, 0 wrong |
| Withheld fourth zero, .001 | 33/33 | $5.841\times10^{-7}$ |
| All seven gas ratios, relative error below $10^{-5}$ | 33/33 | $2.023\times10^{-7}$ |
| Control with eleven Euler factors, same ratios | 0/33 | $6.879\times10^{-4}$ |
| All six earlier targets including $r$ and 53 | 33/33 | $2.095\times10^{-5}$ at 53 |
| Fixed pair (6,8), both 59 and 61 at .001 | 33/33 | .000286 |
| Wave, gas and all required weights through 67 | 33/33 | .000228 at 67 |
| Same checks plus 71 within .10 by either specified method | 31/33 each | .100993 |

Numerical maxima are rounded up. The meshes differed by at most
$2.35\times10^{-12}$ on the zeros and $4.61\times10^{-12}$ on the
ratios. The independent triples agreed with both direct integrals
to .000047. The finite reconstruction count audit settled 426
zeros across 33 reconstructions, including zeros beyond the
four used for matching and scoring. See the [two-mesh results](t206_results.json).
The finite product control concerns seven values in the half-plane
of absolute convergence. This test does not compare zeros of
finite products.

## Where the forecasts worked and failed

The maximum spread across the applicable grids and projections
for 53 through 71 was below $1.79\times10^{-9}$. All registered
agreement checks passed at $10^{-6}$. State numbers below are
one-based catalogue indices. Counts agree on each reference.

| Estimator at 67 | Within .10 | Within .001 | Maximum error |
|---|---:|---:|---:|
| First difference from estimates at 61 | 25 | 1 | .676238 |
| Original nine-parameter joint fit | 20 | 1 | 1.366926 |
| A, refit around improved $r$ and 37, 34 pairs | 33 | 23 | .001572 |
| B, same fit with a 35th pair | 33 | 2 | .007893 |
| A corrected for 71 from the disagreement | 33 | 33 | .000228 |
| Shared interval midpoint | 33 | 33 | .000228 |
| C, fit 71 explicitly on 35 pairs | 33 | 33 | .000228 |

* The first difference beat the joint fit in mean squared error,
  but 25/33 fell short of the required 27. It missed states
  10, 12, 19, 21, 26, 27, 28 and 30.
* Moving the expansion point cut the joint mean squared error
  about 115,000-fold. Adding one site increased it about
  26-fold. The added site made the effect of 71 easier to
  distinguish from the common signal.
* The [interval calculation](SHARED206.md) explains exactly
  why the correction and midpoint coincide. The explicit fit
  is also closely related. These are dependent checks.
* Both estimates of 71 passed .10 for 31/33, missing states
  13 and 15. Neither passed .001 on any state.
* At 59 and 61, reducing the floor in the selection score
  changed 32 choices, lowering the sum of squared worst errors
  there from about $1.53\times10^{-5}$ to $7.19\times10^{-7}$.
  State 12 got worse. The new rule always selected (6,8), so
  there is no advantage here over that fixed choice.

## Predicting when A would fail

| Model | Median interval width | Calls | False calls | Outside interval |
|---|---:|---:|---:|---:|
| Separate boxes | .004170 | 0 | 0 | 0 |
| Shared, primary floor .003 | .000853 | 10 | 0 | 0 |
| Shared, unit floor | .023061 | 0 | 0 | 0 |
| Shared, zero floor | .000497 | 15 | 0 | 0 |

The primary forecast called passes on 4, 5, 7, 11, 13, 29 and
33, and misses on 2, 10 and 26. Among 23 undecided states there
were 16 passes and seven misses. The full list of actual misses
was 2, 10, 14, 17, 18, 20, 21, 22, 23 and 26. The median width
shrank by a factor of 4.89. **Ten decisions missed the target
of at least seventeen.** The zero-floor comparison was a
diagnostic. It also fell short.

The error of A and the error remaining after correction are
different questions. In the primary model, 30/33 corrected
estimates had a worst-case radius at most .001. The larger radii
were on 21, 28 and 30. This is a retrospective implication of
the saved intervals. All 33 corrected point estimates passed
the numerical test.

[Replay the study and proofs](REPLAY206.md). The next transfer
should keep the extra measurements fixed and distinguish
reference resolution from the error claimed by the reader.

carrier: catalytic_tape
geometry: shared uncertainty in observations of higher prime weights
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score206.py --check
hardware dependency: none
