# When can a measurement that cancels the target improve the answer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score202.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**When it measures an error the first estimate shares.** On 31 fresh
numerical states at $202\le r<204$, we combined twelve equations
so that they canceled the fitted directions, then used their
residuals to correct the earlier estimate of the Hecke weight at 47.
This reduced mean squared error by **65.44%**. Reversing that correction
multiplied the original loss by **2.88**. A full fit using all the
equations gave still smaller errors. Its remaining error led to
[a successful prediction for 53](HEIGHT202.md).

## What was blind

[The protocol](TRANSFER202.md) was frozen in `e1c813f6`, after
development on [200–202](BAND200.md). The two matrix searches
agreed on 31 candidates. The scalar search recovered 30, all
included. See the [survey](t202_survey.json). Completeness is open.

The observer saw eleven labeled prime weights through 31, rounded
to millionths, and used modular symmetry and the search ceiling.
The search started at 8. There was no packet-specific parameter,
band floor, state identity, wave or target weight in the solve.
The [forecasts](t202_predictions.json) were frozen in `abf0489f`.
[Matches](t202_matches.json) were frozen in `e2d744d4` before
[the fourth roots](t202_fourths.json).

The old rank and size checks caught five bad anchors. Three other
fits stopped at the edge of their allowed interval. Those three
still looked admissible. All eight initially missed the joint
targets for $r$ and 37. One rerun at .010 instead of .020 globally
recovered all eight. That raised this score from 23/31 to 31/31.
We spent 39 searches, 906 local evaluations and 1,081,422,720
global products in the inherited accounting. The full fit added
29 reflection pairs per case. [Per-packet costs and failures](t202_geometry.json)
include local and derivative products. These counts omit the work
of building the reference catalogue.

## How the correction works

For one coordinate let $u$ be the row mapping disturbances into
the outer estimate. In $y_i=M_i x+N_i\epsilon$, the five columns
of $M_i$ describe changes in 37, 41, 43, 47 and $r$. Choose seven
rows $Z$ with $ZM_i=0$. Then $Zy_i=B\epsilon$ with $B=ZN_i$.
The predicted part of the outer error is
$v\epsilon=uB^+Zy_i$, with $v=uB^+B$. The pseudoinverse makes $v$
the orthogonal projection of $u$ onto the row space of $B$.

For unit covariance the initial variance is $\|u\|^2$. Subtraction
saves $\|v\|^2$, addition costs $3\|v\|^2$. The projector gives
zero improvement if the disturbances are orthogonal. These are
linear statements conditional on the chosen error model. The
measurements reuse the same eleven inputs and impose additional
constraints from known symmetry. They do not reveal new independent
data. The cancellation holds for the linearization.

For realized errors $e_i$ and proposed subtractions $d_i$, the exact
criterion for lower squared loss is
$2\sum e_i d_i>\sum d_i^2$. Here $\sum e_i d_i/\sum d_i^2=1.0334$.
A good aggregate result can coexist with bad individual corrections.

| Estimate of 47 | RMS error | Worst absolute error |
|---|---:|---:|
| Outer 17 pairs | 3.548e-5 | 7.093e-5 |
| Subtract the residual estimate | 2.086e-5 | 5.039e-5 |
| Reverse the correction | 6.022e-5 | 1.337e-4 |
| Use all 29 pairs jointly | 1.494e-6 | 2.406e-6 |

The table uses grid two. Both grids passed the 25% reduction
prediction. The correction improved 22 cases. Reversing it beat
the outer estimate on states 1, 15 and 25. Removing any single
case left reductions of 60.79% to 69.44% on grid two. These are
sensitivity checks on the same 31 states.

The [model](monitor202.py) forecast 31.58% savings. After grading,
[replaying the actual input rounding](t202_sources.json) gave
linear contributions to MSE of 1.228e-9 before and 4.353e-10
after, a reduction of 64.55%. The assumed separate noise floor
alone contributed about 1.1e-9 to each predicted MSE. The actual
residual after accounting for rounding had MSE near 4.22e-12.
The assumed floor and the particular rounding errors both matter.
The full fit's linear rounding contribution was only 1.84e-16.
This motivated the next test.

## From the same packets to the conformal primon gas

In [Hartnoll and Yang's model](https://arxiv.org/html/2502.02661v2),
a state fixes prime weights in an Euler product and a wave in the
dilatation basis. Here the forecast waves both use only the original
eleven rounded weights. The full arm changes the fitted $r$. It
does **not** insert the new prime estimates into the wave.

| Test on the second integral mesh | Retried anchor | Full |
|---|---:|---:|
| Correct reciprocal match, first three roots within .03 | 31/31 | 31/31 |
| Worst withheld fourth error, cutoff .001 | 1.9172e-6 | 1.9082e-6 |
| Worst relative error over seven ratios, cutoff 1e-5 | 2.053e-7 | 2.051e-7 |
| Joint wave and ratio passes | 31/31 | 31/31 |

Across both meshes the maximum root difference was 2.12e-13 or
less, and the largest relative ratio discrepancy was below
1.77e-13. Both finite wave audits resolved 396 zeros in total
per arm. The [direct integrations](t202_direct.json) use a
separate PARI/GP implementation with the same catalogue and a
47-term truncation. The [eleven-factor product](GAS196.md) alone
passed all seven sites on 0/31. The wave adds modular structure.
It already passed with the simpler anchor. The hidden-weight
results have greater power to distinguish the two methods here.
All [checks](t202_results.json) are numerical within this model.
They do not establish an exact infinite spectrum or an observation
of a black hole.

## What was verified

* [Lean](Monitor.lean) checks cancellation and loss identities for
  finite lists of rational pairs. The projection theorem assumes
  orthogonality. [Independent rational elimination](exact202.py)
  rebuilt a seven-row null basis from the binary64 system, checked
  exact cancellation and orthogonality for 47 in all 31 cases,
  and reproduced the corrections within 3.78e-17. It treats the
  floating outer operator as given. [Raw checks](t202_exact.json).
* The [FormalGen driver](../monitor202/certify.py) runs the two
  executable laws on 31 packets and both reference grids. It
  checks each transferred value and squared loss against a
  separate expansion, rejects an out-of-domain input, then
  verifies [two linked](../monitor202/evidence_errors.json)
  [receipts](../monitor202/evidence_losses.json). These 62 point
  proofs start from recorded estimates, corrections and reference
  coefficients as exact rationals. The numerical search, SVD,
  reference values and physical model remain outside the proof.
* [Run order and checks](REPLAY202.md) separate the experiment,
  reference calculations and evidence replay.

carrier: catalytic_tape
geometry: orthogonal projection of a shared error onto residuals that cancel the fitted signal
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score202.py --check
hardware dependency: none
