# What transferred to the 210–212 band?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh judge210.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**The correction at 103 transferred. The fixed pair of gas
measurements did not.** A single adaptive measurement beat
every fixed single site, but missed its registered 90% target.
One of those misses led to a [test of what a message needs to
say](ADVICE210.md). On that state, every two competing lengths
can share a test on the numerical data. Three lengths together
cannot.

This is a numerical calibration in the odd level-one Maass
sector of [Hartnoll and Yang's model](https://arxiv.org/html/2502.02661v2).
The physical input is the proposed correspondence. We compute
with state-dependent Hecke weights, modular reflection and the
associated L-function. This tests the information cost of a
decision in that model. It supplies no observations of a physical
singularity and no proof about arbitrary forms.

## Which verdict counts?

The [original registration](TRANSFER210.md) covers all 32
admissions. Both columns below divide by 32. A failure of
the reference check counts against every joint result.
The [supplement](EDGE210.md) uses the same 29 original forecasts
and three additional forecasts after examining search traces.

| Requirement | Original | With retries |
|---|---:|---:|
| Reciprocal first-three match at .03 | 29 | 32 |
| Also fourth zero within .001 on both meshes | 29 | 32 |
| Also all seven gas ratios below relative error $10^{-5}$ | 29 | 32 |
| Also pass the reference and count checks | **28** | **31** |
| Also all earlier prime checks through 61 | 26 | 28 |
| Also corrected 67 and the registered estimates through 97 at .03 for 97 | **25** | **27** |

[Original grades](t210_results.json) and [supplemented grades](t210_extra_results.json)
retain the complete intersections. State numbers start at 1,
shuffled packet numbers at 0. Packets 3, 21 and 28 correspond
to states 18, 3 and 28. State 17 is packet 0.

## The reference itself failed a check

The independent integrations used the first 47 Fourier
coefficients and two quadrature rules. The maximum disagreement
between meshes was $1.68\times10^{-11}$ for the zeros and
$4.50\times10^{-11}$ for ratios. The largest fourth-zero error
of the forecasts was $2.62\times10^{-6}$, rounded up. The largest
relative ratio error was $2.23\times10^{-7}$ or less. Both 11- and
25-factor products failed the seven-site test on every state.
The longer product improved the worst error on both meshes
on all 32 and the wave improved it again.

On **state 17** the 64-term comparison wave put the second zero
at 1.328659547. Both direct integrals put it near 1.325453650.
The gap .003205897 passes the .03 identification threshold but
fails the separate .001 cross-check. The [comparison](t210_waves.json)
had the largest condition number on the panel. The count audit
had no unsettled case.

A [later diagnostic](t210_wave_audit.json) kept the rounded
spectral seed, sample grid, tape, random gain and root finder
fixed. It varied two aspects of the separate comparison wave.

| Fourier terms | Quadrature nodes | Maximum first-three error on state 17 |
|---:|---:|---:|
| 64 | 1216 | .003205897 |
| 64 | 1536 | .003307722 |
| 72 | 1216 | .000023436 |
| 72 | 1536 | .000071301 |

Increasing the term count helped on both grids. The condition
number stayed above 5,100. The 72-term fit at 1216 nodes also
improved state 18, the next largest condition number, and
state 23, the largest held-out residual. Replacing only those
three readings in a diagnostic copy left both match lists
unchanged and removed the discrepancy. This suggests a truncation
problem. It leaves the registered failure intact and does not
establish reliability of a 72-term fit on unseen states.

## Recovering weights and correcting their effects

The following are individual prime comparisons against the
coefficient grids. Their reference checks use coefficient
grids and do not depend on the faulty wave comparison. They include state 17.
[All corrections](t210_feedback.json) were sealed before the
comparison grids. The [prior experiment](TAIL208.md) selected
the rule on an earlier band.

| Within .03 at 103 | Original 29 outputs | Three retries | Combined |
|---|---:|---:|---:|
| Four readings | 10 | 2 | 12 |
| Subtract the predicted effect of 107 | 29 | 3 | 32 |
| Reverse the sign | 4 | 2 | 6 |

On the 29 original predictions the mean squared error ratio was
about .00598 on every reference. Including the three additional
predictions, the ratio was .005865 and the reversed sign gave
4.0623. Maximum absolute error fell from .079673 to .007183.
The correction improved 31 individual errors. State 19 still
passed but got worse. The [107 estimate](t210_checked.json)
had the right sign on 31 yet passed .10 only 10 times.

The 52nd reflection pair supplied a residual. The modeled
contribution of 107 was 71.85% to 79.29% of the sum of absolute
gains. Canceling its response agreed with the weighted median
rule. The [128 rational witnesses](t210_optimal.json) and
[11 Lean laws](Correction.lean) give a conditional minimax
statement for the shared 77-coordinate error box and one scalar
residual. They make no optimality claim beyond that information.

The [other grades](t210_extra_judge.json) show why the
individual successes cannot substitute for the entire test.

* The original 32-pair check at 59 and 61 missed states 18,
  20 and 27 at .001. The separately predicted 38-pair version
  passed both on all 32. Corrected 67 missed state 31 by
  reaching .0014553 absolute error.
* At 67 the initial interval made six decisions, all passes.
  It predicted no miss. The sequential rule needed 26 extra
  readings and then correctly classified all 32, including
  misses of the initial estimator on 4 and 31. Cancellation
  failed to equal the exact interval midpoint on 12, 28 and
  31. The [criterion](dominance206.py) detects the lost endpoints.
* The signed correction at 71 cut mean squared error by about
  8.54% against a target of 75%. At 89 the nominal radius fell
  throughout while the mean squared error grew 4.45 times.
  The inconsistency alarm fired on every packet. Solving for
  both 89 and 97 passed .001 and .03 respectively on all 32.
  Only four estimates at 97 passed .001.

## Seals, cost and provenance

1. `0d00e60c` registered the new band. `ad73f22a` isolated
   the protocol. Both matrix searches found 32 states, covering
   29 scalar admissions from 30 minima with [no flags](t210_survey.json).
   Catalogue completeness remains open.
2. `0f0f70e0` preserved [29 forecasts](t210_predictions.json),
   the [search log](t210_search.json) and three abstentions.
   The search started at 8, using eleven coefficients through
   prime 31 rounded to millionths, a ceiling of 212 and the
   model. It made 58 sweeps and 88 local fits.
3. The downstream four-reading calculation stopped on missing
   input before saving results. The [endpoint rule](EDGE210.md)
   recentered the first edge-only candidate of the second sweep.
   [Four extra local fits](t210_retry.json) cost 115 evaluations
   and no new global sweep. `10fa92e4` sealed those three
   predictions and the [four readings](t210_four.json).
4. `92b1c6b2` sealed the [signed corrections and sites](t210_choices.json).
   `6d0bf6be` sealed the [original matches](t210_matches.json),
   [supplemented matches](t210_extra_matches.json) and [menus](t210_menu.json)
   before the fourth zeros and gas answers. `b5c87733` saved
   the fourths and general game theorem. `93fb21b5` recorded
   the prime grids and grades.
5. `3209ae47` retained the independent integrals, both grades,
   gas decisions and fault. `227c50ef` and `52137823` preserved
   the witnesses and linked FormalGen evidence. `cb398371` and
   `41d849b5` added the post-result tests. See the
   [measurement analysis](ADVICE210.md) and [replay](REPLAY210.md).

carrier: catalytic_tape
geometry: a held-out search with separate tests for numerical reliability and distinguishability
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh judge210.py --check
hardware dependency: none
