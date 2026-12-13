# Transfer to 196–198

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**All 31 candidates passed the identification and independent
fourth-zero tests.** The new shared fit got all 31 weights at
47 within .003. The original fit missed one. Only 17 cases
admitted a conditional guarantee at that tolerance without
additional information. A single bit from a sensor allowed to
inspect several precise input weights covered the remaining 14.

## What was sealed, and when

This is a transfer test of the [previous findings](BAND194.md)
on a new numerical band in the [Hartnoll–Yang model](https://arxiv.org/html/2502.02661v2).
It concerns candidate odd level-one Maass states. The two
grids and the direct quadratures implement the same model.
There are no measurements of astrophysical black holes.

| Lab commit | Stage |
|---|---|
| `155fa860` | [Test and predictions](TRANSFER196.md) before constructing the panel |
| `3c30bac1` | [Forecasts](t196_predictions.json) and [questions](t196_questions.json) before comparison waves |
| `048053b5` | [Certificate replay](t196_verification.json) and [supplementary gas predictions](t196_gas_predictions.json) before direct integration |
| `0d779c63` | [Reciprocal matches](t196_matches.json) before fourth roots |
| `139547c0` | [Fourth estimates](t196_fourths.json) and [scoring rules](score196.py) |
| `a312f596` | [Direct integrals](t196_direct.json) and [primary scores](t196_results.json) |
| `a53250eb` | [Gas scores](t196_gas_score.json) and [follow-up design](ABLATE196.md) |

The [panel search](t196_survey.json) projected 70 and 68
candidates on two grids. Each admitted 31. All were paired
uniquely. The scalar method proposed 27 and admitted 24, all
in the matrix set. Three rejected candidates disagreed on both
parameter and coefficients between grids. The seven matrix
additions have one-based state numbers 1, 2, 5, 6, 14, 15 and
25. Completeness remains open. Across the admitted set the
maximum grid gap was below $1.17\cdot10^{-12}$ in parameter and
$1.78\cdot10^{-9}$ in coefficient. All 372 input roundings
agreed.

## Blind predictions

The [reader](forecast196.py) received only twelve prime weights
through 37 in shuffled packets of integer millionths. It used
modular reflection, the upper limit 198 and the global search
from 8. The moving window used $\lceil8r\rceil/8+30$ with ±228
for local correction. The second estimator reused the same
trials and the [fixed shared error directions](SHARED194.md)
in 17 equations. Neither arm used a sensor reply to predict
a weight or a wave.

| Second grid | Original moving fit | Shared fit |
|---|---:|---:|
| All three raw weights within .01 | 31/31 | 31/31 |
| Weight 47 within .003 | 30/31 | 31/31 |
| Median absolute error at 47 | .000538883 | .000165113 |
| Maximum absolute error at 47 | .004618282 | .000706343 |
| Mean square error at 47 | 1.65899e−6 | 7.20921e−8 |
| Reciprocal match on three zeros at .03 | 31/31 | 31/31 |
| Matched and fourth within .001 | 31/31 | 31/31 |
| Largest absolute fourth error | 1.437e−6 | 1.424e−6 |

State 3 was the original .003 miss. The shared fit improved
26/31 estimates at 47 and reduced mean square error 23.01-fold.
The score's `paired47` compares the original arm first, so its
five wins are the five cases favoring the original. The first
grid had the same pass counts. The shared maximum errors at
41 and 43 were .000001341 and .000005188. Both signs and the
twelve-way bin at 41 were correct on both grids for every
shared forecast. Only bins 4 through 7 occurred, with counts
5, 10, 12 and 4.

The search cost 814,955,067 site-frequency products in 42,303
global trials. Applying ±228 throughout at those identical
trial points would cost 1,389,272,823, a saving of 41.34%.
The two direct integrations agreed on the first four positive
zeros within $2.67\cdot10^{-8}$. The separate comparison triples
agreed with the direct roots within .00004803. Each arm's finite
wave audit counted 393 zeros across its 31 stored waves, with
no unresolved screen cells. Exact integer counting applies
only to the finite series.

## Guaranteed answers versus good guesses

[The linear system](BOX194.md) allows each normalized error to
range independently in $[-1,1]$. Every interval included the
reference on both grids. For each grid we also found a joint
witness for all four parameters and all 17 equations with the
actual input rounding errors. By contrast, the Euclidean
unit-ball assumption admitted any solution on only 8 packets
and contained the reference on only 2. All 31 passed each
of its four separate marginal checks. This repeats the earlier
failure of marginal tests to diagnose joint feasibility.

All interval centers at 47 were within .000757 of the second
grid. Only 17 intervals guaranteed .003. The maximum radii at
41, 43 and 47 were .00001143, .00003225 and .00426247. The
intervals fixed both signs and the bin at 41 on every packet.
Under truth of the linear envelope and the [independent tail
bound](COMPLEX194.md), each set of midpoints meets the sufficient
.01 premise for a factor of 1.004 on $\Re s\ge5/2$. The checks
on these candidates cannot establish those bounds for all
solutions of the nonlinear equations.

| One-bit policy | Certified cases | Bits sent | Precise coordinates inspected | Most on a packet |
|---|---:|---:|---:|---:|
| No question | 17 | 0 | 0 | 0 |
| Prime 2 | 19 | 2 | 2 | 1 |
| Best fixed prime, 5 or 13 | 20 | 3 | 3 | 1 |
| Select one prime per packet | 22 | 5 | 5 | 1 |
| Full mixed sensor | 31 | 14 | 168 | 12 |
| Reduce the support of each mixed bit | 31 | 14 | 66 | 11 |
| Use one prime when sufficient, otherwise reduced | 31 | 14 | 53 | 11 |

A policy abstains when it has no certificate. The sensor sees
the precise values, while the observer gets only its binary
answer. The question is determined by the public packet.
Communication counts omit the common specification of the
question. The last row combines the precomputed rules. It is
a sufficient cost, with room for cheaper sensors.

For each of the 14 wider intervals, we evaluated every single
prime. Fourteen of 168 prime-packet combinations admitted a
cut. The other 154 had witnesses defeating any binary code of
that coordinate. In 134 of those, the same reading admitted
two targets more than .006 apart. All 14 mixed questions had
optimality witnesses. The [replay](verify196.py) checked 186
original and 336 restricted endpoints, plus the 14 paired
optima, without a numerical optimizer. The [two-grid evaluation](assess196.py)
reconstructed the replies from precise grid values. There were
no reply disagreements or errors above tolerance on a certified
case. The mixed sensors apply to an explicitly stronger access
model than a single-prime sensor.

The [message law](MESSAGES196.md) generalizes this result.
The numerical observation that all 14 dual weights were one
half led to a [separate test](ALPHABET196.md) of the equality
condition for larger alphabets. It was exact in all 14 cases
with three replies and in 8 cases with eight replies. A
strict inequality allows better recovery than the simple
formula predicts.

## Predicting the gas from a normalized wave

This [supplementary test](GAS196.md) followed the sealed
forecasts. The gas references were still unseen. For each
state, predict seven ratios $L(s)/L(5/2)$, two on the real
axis and five on $\Re s=5/2$. Taking ratios eliminates the
unknown amplitude of a radial profile. The gamma factors still
require an estimate of $r$.

One observer multiplied Euler factors. The other integrated
the corresponding normalized radial samples with the
reflection kernel. Both started with the same twelve measured
weights. The wave computation used the fitted parameter and
modular structure. We also supplied both routes with the same
three inferred prime weights. The [direct reference](t196_gas_direct.json)
instead used the second grid and Gauss integration of the
Fourier expansion in $y$. The original zero routine ran before
the seven additional integrals in each process. Its zeros
reproduced the original direct results exactly. The extended
integrations reproduced in reverse order.

| Route | Median relative error | Worst relative error |
|---|---:|---:|
| Product through 37 | 1.54502e−4 | 6.73383e−4 |
| Product through 47, original fit | 9.59828e−5 | 4.39620e−4 |
| Product through 47, shared fit | 9.59451e−5 | 4.39767e−4 |
| Wave, original fit | 3.53393e−8 | 2.15756e−7 |
| Wave, shared fit | 3.53420e−8 | 2.15765e−7 |

The shared wave beat its corresponding product in all 217
comparisons. The ratio of median errors was 2,715. Each
wave improved the worst error on every state. The inputs
and seven tasks per state are correlated. The two reference
meshes disagreed by up to $2.19\cdot10^{-8}$ in relative
terms. The wave versus product gap is large on that scale.
The difference between the two wave methods is too small
to establish a meaningful improvement in gas ratios.

| $s$ | Shared product median | Shared wave median | Shared wave maximum |
|---|---:|---:|---:|
| $3.5$ | 5.813e−5 | 2.170e−8 | 7.902e−8 |
| $4.5$ | 5.907e−5 | 3.201e−8 | 1.107e−7 |
| $2.5+i$ | 1.075e−4 | 2.963e−8 | 1.170e−7 |
| $2.5+5i$ | 1.228e−4 | 7.547e−8 | 1.939e−7 |
| $2.5+20i$ | 9.576e−5 | 5.690e−8 | 1.741e−7 |
| $2.5+50i$ | 1.103e−4 | 7.660e−8 | 2.158e−7 |
| $2.5+100i$ | 1.114e−4 | 3.210e−8 | 6.800e−8 |

## Which weights made the difference?

After seeing those scores, we [specified a control](ABLATE196.md)
and [reconstructed the same waves](t196_ablation.json) while
removing prime inputs from the final step. We first reproduced
the full 1025 integer samples exactly on every state. The same
parameter was retained throughout except in the last row.
Each direct Dirichlet sum used the identical coefficients
through term 47 as the corresponding folded integral.

| Last prime retained | All 7 errors below .00001 | Worst wave error | Median direct-sum error |
|---|---:|---:|---:|
| 19 | 0/31 | .001681 | .0005641 |
| 23 | 0/31 | .0007732 | .0004600 |
| 29 | 4/31 | .0003255 | .0003650 |
| 31 | 31/31 | 2.158e−7 | .0003255 |
| 37 | 31/31 | 2.158e−7 | .0002929 |
| 41 | 31/31 | 2.158e−7 | .0002472 |
| 43 | 31/31 | 2.158e−7 | .0002334 |
| 47 | 31/31 | 2.158e−7 | .0002122 |
| 37 with $r+.01$ | 22/31 | .00003049 | .0002929 |

Removing 41, 43 and 47 changed 187 of the 217 ratios by
exactly zero in the stored calculation. The largest numerical
change was $5.77\cdot10^{-16}$. This comparison is between
two computed predictions. Its size is well below the precision
of the reference comparison. Keeping primes through 31 instead
of 29 reduced the worst error on every state. At this term
limit the added prime changes only term 31.

The [earlier turning-point observation](../spectral_170_178/TURNING_POINT.md)
suggests why. In log height, the [Bessel equation](https://dlmf.nist.gov/10.45#E1)
changes sign at $2\pi n y=r$. The folded integral starts
at $y=1$. Here $r/(2\pi)$ lies between 31.19 and 31.52.
Mode 31 has a turning point inside the domain. The next
prime 37 is already on the decaying side. The same weights
that can be recovered by deliberately placing measurements
at other heights can have very little effect on this integral.

[The tail estimate](FOLD196.md) at `519297a3` makes this
quantitative under exact inputs. For a genuine state in this
band, the exact $r$ and eleven exact prime weights through
31 suffice for relative error below $2\cdot10^{-7}$ in the
folded ratios on all three tested real parts up to imaginary
height 100. That bound uses continuous integration and omits
terms starting at 37. The numerical experiment also uses
rounded weights, a fitted parameter and a finite mesh. Its
error need not be below the analytic tail bound.

**Next test.** Can the observer find $r$ and identify the
state using just the first eleven measured weights? In this
run all parameter searches still used twelve. A fresh comparison
should freeze both searches before scoring and retain the
seven gas ratios, reciprocal matches and independent fourths.
A good prediction of the ratios at a supplied parameter
cannot establish a sufficient search budget.

## Reproduction

Use the [same environment](README.md#evidence-and-reproduction)
and the Lab's managed disk-backed Scratch. The first comparison
of results is the registered transfer. Gas and alphabet tests
are separate records. The commands below check each stored
stage, including its source hashes.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B -m unittest -v test_choice test_joint test_counts192 test_194 test_196
python3 -B reference196.py panel --workers 4 --check
python3 -B forecast196.py fit --workers 4 --check
python3 -B questions196.py --check
python3 -B verify196.py --check
python3 -B gas196.py predict --check
python3 -B reference196.py wave --workers 4 --check
python3 -B forecast196.py match --check
python3 -B forecast196.py fourth --check
python3 -B reference196.py direct --workers 8 --gp "$PARI_GP" --check
python3 -B score196.py --check
python3 -B alphabet196.py --check
python3 -B verify_alphabet196.py --check
python3 -B gas_reference196.py --workers 8 --gp "$PARI_GP" --check
python3 -B gas196.py score --check
python3 -B ablate196.py --workers 4 --check
python3 -B fold196.py --check
```

carrier: catalytic_tape
geometry: blind transfer, optimal binary sensors and the effect of omitting prime weights
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score196.py --check
hardware dependency: none
