# What did eleven prime weights identify on 208–210?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The wave reader identified every admitted state, passed every
withheld fourth zero and passed seven normalized gas ratios per
state. **The full chain that also required the registered prime
estimates passed 32 of 33.** One earlier estimate of the weight
at 61 missed its tolerance.

The [two-probe experiment](PROBES208.md) found that two gas
ratios separate the reconstructed wave from four lengths of
partial Euler product, even when the factors can vary. The
[error analysis](TAIL208.md) explains how a reader could be
right within .001 yet wrong about its own precision on every
state. [Replay and custody](REPLAY208.md) includes the live
FormalGen tests.

This is a finite numerical experiment in
[Hartnoll and Yang's near-singularity model](https://arxiv.org/html/2502.02661v2).
The data are state-dependent Hecke weights of odd level-one Maass
forms and the model supplies the reflection equations. This
says nothing directly about observations inside a black hole,
completeness of the catalogue or arbitrary automorphic forms.

## What was known and when

* [Registration](TRANSFER208.md) `371fcf34` and reader `ccd744e2`
  preceded the comparison calculations. Both projected searches
  admitted the same 33 states. They covered the 30 scalar
  admissions from 32 minima. The [survey](t208_survey.json)
  recorded no flags.
* [Predictions](t208_predictions.json) and [extensions](t208_extension.json)
  `57fda10a` used eleven shuffled integer millionths through prime
  31, the model and a ceiling of 210. Each search started at 8.
  Twenty packets repeated the .020 sweep with .010 spacing.
  Packets 6, 11 and 27, numbered from zero, needed the second
  candidate. The [search log](t208_search.json) includes 53
  sweeps, 56 trials and no abstention.
* After the interruption, the comparison jobs resumed from those
  sealed forecasts. The [triple matches](t208_matches.json)
  `1fe1c001` came before opening fourth zeros or running direct
  integration. The [direct observations](t208_direct.json)
  `287f63ab` and [joint scores](t208_results.json) `9cce3c19`
  preserve both quadratures.
* The [later four-reading comparison](FOUR208.md) used the same
  states after examining results through 97. It held out new
  targets. The [107 correction](FEEDBACK208.md) followed those
  grades. The [gas exclusion tests](GAP208.md) preceded viewing
  any gas comparisons. The choice of two probes followed them.

## Match, zero and gas checks

The match requires reciprocal uniqueness using the first three
positive zeros within .03. The fourth must pass .001 on both
independent numerical quadratures. They use the catalogue's
second spectral parameter and first 47 Fourier coefficients,
PARI/GP K-Bessel evaluations and Gaussian integration.
The wave reader uses the reconstructed spectral parameter and
the original packet. Gas errors are the maximum absolute
relative error over all seven sites and both meshes. They must
be strictly below $10^{-5}$. Numerical maxima below round up.

| Check | Successes | Largest error |
|---|---:|---:|
| Triple identity | 33/33 | No wrong or ambiguous match |
| Fourth zero | 33/33 | $1.891\times10^{-6}$ |
| Gas ratios from reconstructed wave | 33/33 | $1.931\times10^{-7}$ |
| Gas ratios from eleven Euler factors | 0/33 | $6.854\times10^{-4}$ |
| Gas ratios from 25 factors through 97 | 0/33 | $8.356\times10^{-5}$ |

All 33 improved with more factors and improved again with the
wave. The two integrations differed by less than
$4.08\times10^{-12}$ in the four zeros and $1.70\times10^{-11}$
in the ratios. The separate wave triples differed from both
integrals by less than .000095. The finite count audit settled
430 zeros across 33 reconstructions. The independent numerical
procedures share a catalogue, cutoff and model. Agreement does
not bound common bias.

## Which targets failed?

1. The six estimates for 37, 41, 43, 47, the spectral parameter
   and 53 passed their respective .01, .0001, .0001, .001, .0001,
   .001 limits on 33/33. For the fixed 32-pair fit of 59 and 61,
   **state 25** (packet 15) missed at 61 by .00171668 against a
   .001 limit. Both reference grids agree. This is the only
   failure in the cumulative chain through 97 at .03. The
   later 38-pair fit got both 59 and 61 within .001 everywhere.
   That comparison uses six additional pairs and is retrospective.
2. At 67 the initial test made eight correct pass calls and
   left 25 open. It predicted no miss despite five actual misses.
   It therefore failed the requirement to predict at least one.
   The sequential test consulted an extra reading on those
   25 only and gave 28 passes and five misses, all correct.
   The five misses were states 9, 11, 28, 30 and 31. The
   fixed alternative used the extra reading on all 33. The
   saving of eight consultations is specific to this decision.
   The full experiment computed later readings on everyone.
3. At 71, subtracting the estimated effect of 73 cut mean
   squared error by 62.76% on the second reference. The
   prediction was at least 75%. Reversing the sign multiplied
   loss by 3.14. All three comparisons give the same verdict.

For context, the old initial difference estimate of 67 passed
.10 for 19/33. The earlier estimate of 71 from two readings
passed .10 for 31/33. The new cumulative score uses the
registered corrected 67 and expanded fits through 79, not
every discarded intermediate estimator. The [full geometry](t208_geometry.json)
retains all legacy tests. In particular, they also miss the
old half-panel decision target. [Per-state scoring](t208_judge.json)
keeps checks on missing values, sign reversal and reference
resolution separate.

## Higher weights

| Design | Targets | Worst absolute error over those targets |
|---|---|---:|
| Corrected from 34 and 35 pairs | 67 | .000702 |
| Three extra pairs, 38 total | 67, 71, 73 | .00004253 |
| Six extra pairs, 41 total | 67, 71, 73, 79 | .000005974 |
| Eight extra pairs, 43 total | 83 | .00002241 |
| Two readings, 45 and 46 pairs | 89 | .000000862 |
| Same two readings | 97 | .012600 |

All 33 passed .03 at 97. Only three passed .001 there.
The uncorrected difference passed .03 for two and .10 for
five. The largest reference spread through 97 was below
$1.79\times10^{-9}$. All repaired intervals at 89 and 97 were
resolved and covered every reference. No references were replaced.

On the same states, the later [four-reading and fifth-reading
results](TAIL208.md) reached 101 and 103. The first forecast at
103 missed its .03 success count by one. Its subsequent improvement
suggests testing the correction on a fresh band.

carrier: catalytic_tape
geometry: a failing error model, recovered coefficients and conditional limits on partial products
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B score208.py --check
hardware dependency: none
