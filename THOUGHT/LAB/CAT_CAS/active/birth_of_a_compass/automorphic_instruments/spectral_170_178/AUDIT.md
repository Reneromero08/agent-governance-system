# Audit and reproduction for the near-singularity Compass

[Interpretation and example](README.md) · [Policy scores](results.json) ·
[Fixed sites](sensitivity.json) · [Moved sites](turning.json)

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer selective purchases between arithmetic and wave observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical experiment in a supplied modular model
OFF-FRAME: resolves individual Maass states and predicts a withheld node

## What was known when

| Commit | Frozen item | Information available |
|---|---|---|
| `a1a6d80d` | [Primary protocol](PROTOCOL.md) | Prior panels and release coverage |
| `f5cd66f0` | [Intake](band170.py), permuted streams, wave seeds and reference inputs | 109 odd level-one forms in the published tail |
| `342d87a0` | [Ten-weight readings](ten.json) and [completion plan](COMPLETION.md) | 107 failed reflection checks, no new wave or answer inspection |
| `23950fff` | [Estimated weight and radius](completion.json) | Ten weights per call, before comparison to the waves or higher weights |
| `c13423a3` | [Allocation](choose170.py) and [sensitivity plan](SENSITIVITY.md) | Small internal residuals for completion |
| `c140ae4b` | [Wave estimates](guesses.json), [four-band fits](backtest.json), [scorer](score.py) | Three wave zeros available, no extra measurements used for these estimates |
| `8f3ead3e` | [All purchases and pairings](decisions.json) | Longer readings available to their respective policies, fourth predictions withheld |
| `f9f51211` | [Scores](results.json) and [location test](TURNING_POINT.md) | Four-band outcomes known, new placement untested |

Blinding is enforced by inputs to the fitting and decision functions,
recorded order and replay. The complete catalogue excerpts live in the
same repository. The reference computation could run concurrently.
There was no external custodian or cryptographic concealment.

## Primary result and controls

All grades use 109 cases. The final two columns count logical triple
evaluations and diagnostic bits. They exclude public rankings, transport
overhead, fourth forecasts and the cost of generating the wave and
reference panels. Different fit types may have different runtimes.

| Policy | Weights | ID | Both | Fits | Triples | Bits |
|---|---:|---:|---:|---:|---:|---:|
| Ten | 1090 | 61 | 59 | 218 | 109 | 0 |
| Eleven | 1199 | 109 | 109 | 218 | 109 | 0 |
| Thirteen | 1417 | 109 | 109 | 111 | 109 | 0 |
| Sixteen | 1744 | 109 | 109 | 109 | 109 | 0 |
| Unmatched | 1138 | 109 | 107 | 314 | 157 | 0 |
| Unmatched or warned | 1288 | 109 | 109 | 476 | 518 | 259 |
| Warned only | 1288 | 109 | 109 | 476 | 518 | 259 |
| Adjacent ranks | 1145 | 86 | 85 | 328 | 273 | 54 |
| Separated ranks | 1145 | 109 | 108 | 328 | 273 | 54 |
| Public first 55 | 1145 | 109 | 108 | 328 | 164 | 0 |
| Estimate 31 | 1090 | 109 | 109 | 109 | 109 | 0 |
| Estimate then repair | 1090 | 109 | 109 | 109 | 109 | 0 |

There were zero wrong assignments. Ten abstained 48 times, adjacent
ranks 23 times, all other rules zero times. A match requires a valid
increasing triple of positive zeros and a strict reciprocal nearest
neighbor at maximum coordinate distance <= .03 to nine decimal places.
A tie abstains. With estimated 31, states 1928 and 1953 each also
admitted the other as a candidate (.023488767 and .021674447).
Both chose their own wave. A pass requires the correct ID and a fourth
within .03 of the direct reference. [Forecasts](predictions.json)

* The unmatched rule bought 48 extra weights. Its remaining misses,
  1912 and 1982, had correct IDs and fourth errors .051839 and
  .045040. Warning on invalid reflection, an incomplete triple or
  width disagreement above .004 flagged both. It also warned on
  58 successes. The primary reader extended 108, 36 and 6 streams
  successively, finishing with 1 at ten, 72 at eleven, 30 at thirteen
  and 6 at sixteen. Mean 11.8165, worst fourth error .006878.
  Shuffling that allocation 2,000 times with rematching gave 1,030
  perfect runs. Fixed eleven also passed all, with worst error .021274.
* For 55 extensions, separating competing risks beat adjacent ranks.
  A public ranking alone tied the score of the 54-bit method.
  Uniform random placement over 2,000 draws averaged 84.2935, maximum
  92. This adapts the question from [placement advice](../../placement_advice/README.md)
  to an imperfect helper. Its finite path theorem supplies no bound here.
* The wave-assisted estimate used only the 61 original matches. Keeping
  those pairings fixed and fitting the missing coefficient to their
  three wave zeros raised passes from 59 to 61. It recovered 49 signs,
  had correlation .8828, and cut mean squared error from .59796 for
  a zero guess to .15168. Only 2 of 61 estimates were within .01.
  This experiment uses wave information. It cannot identify the
  remaining 48 this way.
* The arithmetic-only follow-up fit the coefficient and r together.
  All ordinary ten-weight fits already used the narrow fallback, so
  the fixed narrow control and ordinary ten are identical here.
  Coefficient mean squared error was 2.5021e-10 or less, versus
  .95764 for zero. Neither estimator had an equally good permutation
  among its 2,000 shuffles. No arithmetic estimate asked for repair.
  The random repair comparison is therefore degenerate.

## Numerical checks

The [LMFDB release](https://doi.org/10.5281/zenodo.15490636) slices
span all level-one indices 1 to 2202. The last odd r is 177.984477.
The interval [170, 178) covers the available tail. There is no claim
that the catalogue exhausts the mathematical spectrum. The preceding
360 states were previously studied and serve as retrospective controls.

* Arithmetic used an r grid from 8 to 180 in steps of .25 with
  bounded refinement of local minima. Inverse Mellin integration
  used +/-192 and the smoothed functional equation used +/-48.
  Reflection at step .08 fell back to .02 for invalid fits. Both
  training and interleaved defects must be <= 1e-6 for a valid fit.
  Completion used .02 from the start. The root scan used step 1/32.
* The [wave](waves.json) used only the rounded r, modular collocation
  with 64 modes and 208 positions, 1216 quadrature nodes and 2049
  radial samples. All 109 triples agreed with the direct calculation
  within .001. Maximum difference was 1.808e-6 or less.
* The [reference](references.json) used PARI/GP 2.17.3 and a separate
  [direct Mellin integral](../five_prime_validation/mellin_reference.py)
  from 256 tabulated coefficients. The two parameter sets used
  192/208 bits, Gauss settings 104/120, height caps 38/42, argument
  cutoffs 264/288 and root steps 1/40 and 1/48. Maximum disagreement
  was below 9.735e-15. Four [published controls](https://arxiv.org/abs/1703.08863)
  agreed within 4.694e-14. These are consistency checks of numerical
  estimates. Rounding, missing sign changes and model assumptions
  remain sources of error.
* [Tests](test170.py) check thresholds, ties, invalid signatures, cost,
  the affine decomposition and all 109 ten-only fits in reverse order
  with new tape seeds and Python file opens blocked during estimation.
  Each decision replays with unpurchased readings removed.
  [Independent decimal scoring](independent.py) reconstructs all
  twelve decisions from saved readings without importing the experiment.

## How location changes what is measurable

The sensitivity column uses the even residual derivative with respect
to the hidden weight, projected off the derivative with respect to r,
then divided by the norm of the fitted profile. It uses no answer.
All 469 original fits passed the internal checks. On the lowest band,
105 passed the ID and fourth tests with coefficient error above .1.

| Band | Median sensitivity | Old mean error | At 31 | At 37 | Old matches and fourths |
|---|---:|---:|---:|---:|---:|
| 140 to 150 | 4.93e-8 | 1.42761 | 1.1531e-5 | .92676 | 108/112 |
| 150 to 160 | 1.68e-5 | .08148 | 6.1168e-6 | .85481 | 122/122 |
| 160 to 170 | .002135 | .00041436 | 3.5265e-6 | 1.11355 | 126/126 |
| 170 to 178 | .04921 | .00001020 | 3.7297e-6 | 1.22655 | 109/109 |

These are absolute errors against a six-decimal catalogue. The
[intervention](turning.py) passed both predeclared comparisons in
each band. At least 95% were within .01, and mean error was smaller
at the 31 placement than at the 37 placement. This is a retrospective
comparison with a deliberately displaced control. The 37 placement
still estimates the weight at 31 and never reads the weight at 37.

[Direct check](verify_turning.py) factors integers individually, sums
64 radial modes at the nine sites via shifted Bessel quadrature and
solves for x by least squares without clipping. It shares the frozen
radius and ten inputs, and uses no experiment imports. Maximum difference
from the inverse Mellin estimate was 6.67e-10 or less. The check joins
to catalogue labels by the ten inputs, verifies disjoint panels,
rebuilds both nearest-neighbor comparisons and checks the fourth with
decimal arithmetic. This verifies the calculation on the same states.

## Reproduction

Run in this directory with managed disk scratch and single-threaded
BLAS. Recorded environment was Python 3.14.4, NumPy 2.3.5 and SciPy
1.16.3. These checks use committed files and do not write results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B score.py --check
python3 -B independent.py
python3 -B test170.py
python3 -B sensitivity.py score --check
python3 -B turning.py --check
python3 -B verify_turning.py --check
```

To repeat the computations from the input excerpts, also run the
following before scoring. Only the direct reference stage needs a
PARI/GP 2.17.3 executable. Set GP to its path.

```sh
python3 -B band170.py wave --check
python3 -B band170.py reference --gp "$GP" --check
python3 -B observe170.py ten --check
python3 -B complete170.py --check
python3 -B sensitivity.py fit --check
python3 -B guess170.py --check
python3 -B observe170.py extra --check
python3 -B choose170.py --check
python3 -B forecast170.py --check
```

Optional intake check uses the same three successive release slices
of sizes 1, 15 and 8 MiB as [the original reader](../inputs.py).
Set SLICES to the directory containing `maass-first-megabyte.txt`,
`maass-next-15MiB.txt` and `maass-final-8MiB.txt`. Run
`python3 -B band170.py capture --source "$SLICES" --check`.
Floating-point artifacts can depend on the numerical stack.

carrier: catalytic_tape
geometry: reciprocal triple matches and the placement of extra prime measurements
tape-native loop: borrow, restore, compare, request, seal and check the fourth
repro: python3 -B score.py --check
hardware dependency: none
