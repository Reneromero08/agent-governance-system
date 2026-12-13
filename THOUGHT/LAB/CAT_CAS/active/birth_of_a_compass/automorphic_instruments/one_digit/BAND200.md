# A correct wave can hide a wrong parameter

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The original Compass recovered 30 of 31 candidates on the combined
wave and gas test. A separate retry recovered the last one.** With the
retry, the stricter score including the spectral parameter and the
weight at 37 was 30/31. Recovering one further prime weight worked much
better than recovering two. [FormalGen and Lean](BLEND200.md) show
exactly how the second estimate can amplify a small change.

The experiment transfers an [earlier placement rule](SITES198.md)
to $200\le r<202$ in the odd level-one Maass model. The
[conformal primon gas](https://arxiv.org/html/2502.02661v2) associates
a state's automorphic L-function with both a dilatation wavefunction
and a prime gas. We compare numerical calculations in that model.
This is a test of an observer, with no measurement of a physical
singularity or claim of spectral completeness.

## What the observer knew

It had eleven Hecke weights through 31, rounded to integer millionths,
the prime labels, the modular reflection equation and the search ceiling.
It searched from 8. No identity, band floor, comparison wave or
reference zero was supplied. It used a restored byte loan of the
[shuffled data](t200_eleven.json). At nine sites it fit $r$ and
$c_{37}$ jointly. The local interval was ±.01 around the global
winner with a ±232 integration window. Only $r$ and the eleven inputs
were used to reconstruct the wave and ratios. Inferred prime weights
were held out of both calculations.

| Lab commit | Decision or evidence fixed at that point |
|---|---|
| `0e5d3bc5` | [Predictions and cutoffs](TRANSFER200.md) before generating the new panel |
| `7ecaef6b` | [Convex combinations](HULL200.md) and [reader code](forecast200.py) before fitting the panel |
| `1b2f6d88` | [Blind rank failure](t200_anchors.json), original scoring and [one supplementary retry](FAULT200.md) before grading |
| `a0273cf6` | [Spacing choices](t200_choices.json) before fitting the other spacings |
| `eac2ad27` | [Prime and wave forecasts](t200_predictions.json), [convex choices](t200_hull.json) and [certificates](t200_verification.json) before computing comparison waves |
| `13dd454c` | [Comparison waves](t200_waves.json) and [triple matches](t200_matches.json) before isolating fourth roots |
| `1da6f6ef` | [Fourth roots](t200_fourths.json), [direct calculations](t200_direct.json), [scores](t200_results.json) and the later [FormalGen replay](evidence_inversion.json) |

The [two matrix searches](t200_survey.json) proposed 66 and 68
candidates. Both accepted the same 31. The scalar search accepted 27
of 29 minima and added none. Maximum differences between catalogue
grids were $8.82\cdot10^{-13}$ in parameter and $6.66\cdot10^{-10}$
in coefficients, rounded upward. All twelve checked rounding cells
per state agreed, including the withheld 37.

## Independent tests

Match the first three positive roots using unique reciprocal nearest
neighbors in maximum norm with .03 cutoff. Test the fourth against
direct quadrature to .001. Require relative errors below $10^{-5}$ for
**all seven** $L(s)/L(5/2)$ values at $s=3.5,4.5$ and
$s=2.5+it$ for $t=1,5,20,50,100$. The last column adds errors at
most .0001 in $r$ and .01 in $c_{37}$. Missing results count as failures.

| Reader | Correct matches | Fourth | Gas | All three | Plus both parameters |
|---|---:|---:|---:|---:|---:|
| Anchor, one .020 fit | 30 | 30 | 30 | 30 | 29 |
| Fixed, .015 and .025 | 30 | 30 | 30 | 30 | 29 |
| Adaptive, minimum sensitivity per target | 30 | 30 | 30 | 30 | 29 |
| Pair, best correlated pair | 30 | 30 | 30 | 30 | 29 |
| Independent, same pair ignoring correlation | 30 | 30 | 30 | 30 | 29 |
| Guard, Adaptive plus a separate retry | 31 | 31 | 31 | 31 | 30 |

The direct eleven-factor product passed **0/31** gas tests. Its median
worst relative error was $3.95\cdot10^{-4}$. Guard's was
$1.15\cdot10^{-7}$. Adaptive changed the median worst gas error by just
+0.0115% relative to Anchor on their 30 common cases. The hypothesis
that every reader would pass every target failed. No reader made an
incorrect pairing. The independent integer root checks reported no
unsettled cases among the forecasts issued.

**Reference caveat.** The comparison triples agreed with the direct
values to $1.54\cdot10^{-5}$ or better. The 192-bit and 208-bit PARI/GP
integrations through term 47 differed by at most $1.26\cdot10^{-7}$ on
zeros. Their relative gas disagreement reached $2.89\cdot10^{-7}$,
**failing** the $10^{-7}$ reference criterion on states 4, 6 and 8–31.
Both grids give the counts above. The [256-bit check](t200_mesh.json)
covered those 26 states plus state 3. Differences from the prespecified
208-bit reference were below $4.34\cdot10^{-14}$ on zeros and
$5.19\cdot10^{-14}$ on gas ratios. These checks support the scores
without changing the failed reference criterion. They share the same
finite catalogue and coefficient truncation.

## Two ways the search failed

* **State 8, shuffled packet 7.** The .020 global search selected
  15.76775. All eight local response matrices lost rank and the anchor
  inferred $c_{37}\simeq2.67\cdot10^{13}$. The original placement
  routine stopped. Anchor and Fixed retained their extreme values and
  incomplete root lists. All methods requiring sensitivities abstained.
  Guard repeated the search at .010 when rank was deficient or
  $37c_{37}^2>38^2$. The retry used no grading answers. It found a
  global estimate of 200.59998. After refinement the errors were
  $1.77\cdot10^{-7}$ in $r$ and $4.43\cdot10^{-5}$ at 37.
  This was the only retry. Its rule was designed after seeing a
  failure, so its generality remains open.
* **State 3, shuffled packet 21.** All eight local fits reached the
  same upper search edge, about 200.244896. The catalogue value was
  200.251874. Rank and the prime bound passed. Guard missed $r$ by
  .006978 and $c_{37}$ by .07069. Pair reduced the latter error to
  .002154 but could not change the common parameter. The fourth-root
  error was only .00006356 and the worst gas error .000004151.
  This state had the largest errors on both tests and still passed.
  No other packet reached a local edge. The model for local errors
  missed almost the entire parameter discrepancy on this state.

## Did disagreement predict another prime?

| Task | Original, out of 31 | With retry, out of 31 |
|---|---:|---:|
| Estimate 41 from one difference within .05 | 29 | 30 |
| Correct sign of that estimate | 29 | 30 |
| Estimate 41 jointly within .10 | 18 | 18 |
| Estimate 43 jointly within .10 | 1 | 1 |
| Both joint estimates within .10 | 1 | 1 |

The single prediction met the original 90% target. Only state 31
passed the joint test, far below the proposed half. Joint estimation
improved the absolute error at 41 on just three packets. With the
retry the median errors were .01098 for 41 alone, .07836 for the
joint 41 and 8.604 for the joint 43. State 3 produced the largest
errors, including 36.65 for 41 alone. No estimate was clipped.

The [two linked equations](BLEND200.md) reproduce every defined
estimate exactly before the final rounding. Changing only the .035
fit by a millionth moved 43 by more than .10 on every packet. A
nonzero determinant permits solving two equations. It gives no
assurance that the recovered values are stable at a requested precision.

## Does the best spacing depend on the task?

For 24 of 30 usable packets Adaptive chose different spacings for the
two tasks. The [full record](t200_geometry.json) also includes every
raw result, per-state costs, ties and residuals. Continuous comparisons
below use the same 30 packets. A full-panel comparison of losses is
undefined because of the abstention.

| Reader | Median absolute error in $r$ | Median absolute error at 37 | MSE in $r$ | MSE at 37 |
|---|---:|---:|---:|---:|
| Anchor | 3.560e−7 | 6.515e−5 | 1.62317267e−6 | 4.803e−3 |
| Fixed | 1.821e−7 | 5.432e−5 | 1.62317211e−6 | 1.666e−4 |
| Adaptive | 1.777e−7 | 5.042e−5 | 1.62317210e−6 | 1.666e−4 |
| Pair | 8.680e−8 | 4.381e−5 | 1.62317195e−6 | 1.580e−7 |
| Independent | 1.137e−7 | 4.738e−5 | 1.62317552e−6 | 6.477e−5 |
| Full convex hull | 7.751e−8 | 3.848e−5 | 1.62317194e−6 | 1.564e−7 |

Adaptive beat both fixed designs in both medians, contrary to the
prediction of no improvement over Fixed at 37. After grading, putting
the true rounding errors and coefficients at 41, 43 and 47 into the
local model left median absolute residuals of $3.39\cdot10^{-10}$
and $1.48\cdot10^{-8}$ for Adaptive. It predicted both signs correctly
on all 30 cases, including the large miss on state 3.

| Comparison | $r$ wins / ties / losses | 37 wins / ties / losses |
|---|---:|---:|
| Adaptive vs Anchor | 14 / 7 / 9 | 15 / 8 / 7 |
| Adaptive vs Fixed | 10 / 12 / 8 | 6 / 22 / 2 |
| Pair vs Adaptive | 18 / 2 / 10 | 17 / 0 / 13 |
| Pair vs Independent | 11 / 2 / 17 | 17 / 0 / 13 |
| Hull vs Pair | 10 / 10 / 10 | 22 / 3 / 5 |

Pair improved both medians over Adaptive and both mean squared errors
over Independent. The $r$ gain in mean square was tiny and Pair lost
more often than it won there. The [convex control](t200_hull_scores.json)
strictly reduced predicted risk beyond Pair on 21 parameter and 27
weight tasks. At state 25 the parameter blend used all eight spacings.
The median predicted parameter variance fell from $1.988\cdot10^{-14}$
to $1.098\cdot10^{-14}$. Actual mean squared parameter error fell by
only $3.97\cdot10^{-15}$. Parameter passes stayed at 29 and weight
passes at 30 for the 30 defined cases. Hull made no wave predictions.

## Work and replay

| Reader | Global sweeps | Local fits | Global products | Local products | Response products |
|---|---:|---:|---:|---:|---:|
| Anchor | 31 | 31 | 843489648 | 43508934 | 0 |
| Fixed | 31 | 62 | 843489648 | 88688718 | 0 |
| Adaptive | 31 | 73 | 843489648 | 100518336 | 132598656 |
| Pair or Independent | 31 | 104 | 843489648 | 145497618 | 132598656 |
| Hull | 31 | 183 | 843489648 | 261187272 | 132598656 |
| All eight settings | 31 | 248 | 843489648 | 364846806 | 132598656 |
| Guard | 32 | 75 | 871110846 | 103258530 | 136876032 |

These counts price the local fits each policy would request from
the common sweep. They exclude preparation, root checks, rational
certificates, extra-prime diagnostics and wall time. The calculation
of all eight settings also ran on the supplemental retry.

Use one BLAS thread and set `PARI_GP` to PARI/GP 2.17.3 and
`THOUGHT_LEAN_BIN` to Lean 4.35.0. From this directory, use the
following sequence. The [guard driver](guard200.py) keeps the first
failed placement separate from the extra trial.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B reference200.py panel --check
python3 -B anchor200.py --check
python3 -B guard200.py choose --check
python3 -B guard200.py fit --check
python3 -B hull200.py choose --check
python3 -B verify200.py --check
python3 -B reference200.py wave --check
python3 -B guard200.py match --check
python3 -B guard200.py fourth --check
python3 -B geometry200.py --check
python3 -B hull200.py score --check
python3 -B reference200.py direct --gp "$PARI_GP" --check
python3 -B score200.py --check
python3 -B mesh200.py --gp "$PARI_GP" --check
python3 -B certify200.py --check
python3 -B audit_formal200.py --check
python3 -B -m unittest -q test_choice test_joint test_counts192 test_194 test_196 test_198 test_200 test_formal200
```

The [historical audit](audit_formal200.py) checked 15 saved bindings
across [13 Lean files](t200_locks.json) and read the dependency reports
for 55 theorems. Seven helper reports were added only to in-memory
queries after verifying the original files. [FormalGen details](BLEND200.md)
distinguish this source replay, the directory audit and the numerical
equation tests.

On a fresh panel the first priorities are to test a local-edge alarm
independently of the rank alarm, propagate correlated uncertainty
through the two-prime inversion and start with finer reference meshes.
Do not count the present failures as prospective tests of those changes.

carrier: catalytic_tape
geometry: correlated placement, blind rank alarm and inversion of missing prime weights
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score200.py --check
hardware dependency: none
