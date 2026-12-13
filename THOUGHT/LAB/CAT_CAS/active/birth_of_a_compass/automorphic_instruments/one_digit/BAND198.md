# Eleven prime readings on 198–200

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Eleven readings found all 33 candidates.** Each passed the
three-root match, the independent fourth root and seven normalized
gas ratios. Even the simplest eleven-input method passed all of
those tests. It nevertheless missed the separate precision target
on the spectral parameter in **21** cases.

The [previous intervention](ABLATE196.md) removed the weight at 37
only after finding the state with twelve readings. Here the
[primary observer](TRANSFER198.md) saw only the eleven six-place
prime weights through 31, including during the global search.
It knew the modular reflection equation, prime labels and upper limit
200. Its unknowns included the parameter $r$ and coefficient $c_{37}$.
The search began at 8. No observer got a band-specific lower limit.

## Evidence in order

| Lab commit | What became fixed |
|---|---|
| `7b32e215` | [Protocol and predictions](TRANSFER198.md) before generating the panel |
| `dac2ad37` | [Search](search198.py) and [bias prediction](DIAGNOSE198.md) before fitting packets |
| `0f8fe98a` | [Predictions](t198_predictions.json) and [warnings](t198_warnings.json) before comparison waves |
| `568000c5` | [Algebra and analytic estimates](SEPARATION198.md) and [scoring code](score198.py) |
| `f5edae42` | [Independent triples](t198_waves.json) and [pairings](t198_matches.json) before fourths |
| `3c64b7e5` | [Fourth predictions](t198_fourths.json) and [retrospective design](SITES198.md) |
| `fda1b8e9` | [Local fits and spacing choices](t198_sites.json) before grading that design |
| `ba7d33e1` | [Direct integrals](t198_direct.json), [primary results](t198_results.json), [bias results](t198_diagnosis.json) and [site scores](t198_site_scores.json) |

The [matrix search](t198_survey.json) proposed 74 and 68 candidates
on two collocation grids. Each admitted 33. The scalar search found
the same 33. All 396 input roundings agreed. The maximum grid gaps
were $6.26\cdot10^{-13}$ in parameter and $1.35\cdot10^{-10}$ in
coefficients, rounded upward. Completeness remains open.

The [eleven](t198_eleven.json) and [twelve](t198_public.json) inputs
were separately shuffled and read in separate processes. The
[forecast code](forecast198.py) only reads the designated packet
file for each fit. Predictions used the readout of a restored byte
loan. The inner method searched using nine sites spaced by .01 in
log height, then estimated $r$ and $c_{37}$ jointly at spacing .02.
Project did the same with global spacing .02. The **local** change
between plain and project isolates the effect of fitting the missing
weight. Even when estimated, 37 was left out of every eleven-input
wave. Drop used the twelve-input parameter and eleven-input wave.

## What an accurate answer can conceal

Every row below achieved **33/33** reciprocal matches at .03 in
maximum norm, **33/33** independent fourth errors at most .001,
and **33/33** states with all seven gas errors below $10^{-5}$.
No missing triples, wrong identities, abstentions or local bound
hits occurred. The parameter target of .0001 was scored separately.

| Observer | Parameter passes | Median absolute parameter error | Maximum fourth error | Maximum relative gas error |
|---|---:|---:|---:|---:|
| Twelve | 33 | 1.96e−7 | 5.44e−7 | 1.97e−7 |
| Drop | 33 | 1.96e−7 | 5.43e−7 | 1.97e−7 |
| Plain | 12 | 1.98e−4 | 1.36e−5 | 1.75e−6 |
| Project | 33 | 1.86e−7 | 5.63e−7 | 1.97e−7 |
| Inner, primary | 33 | 1.84e−7 | 5.63e−7 | 1.97e−7 |

All global estimates were within .01. Narrowing the global spacing
reduced the largest eleven-input starting error from .0017964
to .0002173. Both joint fits recovered 37 within .01 for every
candidate. The largest absolute weight error was below .000700.
Changing only the local fit from plain to project reduced median
parameter error **1,061-fold**. The tighter global spacing had
little effect after this local correction.

For example, on candidate 10 the plain parameter was high by
.001795689. Its fourth root was still within .000009275 and
the worst gas ratio within .000001747. The [prediction from local
geometry](SEPARATION198.md) was a positive bias of .001794917
before consulting the reference. This used a joint fit on the
same packet, so making the prediction also costs that fit.

The [diagnostic](diagnose198.py) selected 31 packets with predicted
bias magnitude at least .00001. It got the sign right in **31/31**.
Subtracting the prediction reduced median absolute error across
all 33 from .000197826 to .0000001911. These are first-order
predictions for a nonlinear solver. The [six Lean theorems](Separation.lean)
cover the linear algebra. The [FormalGen receipt](t198_verification.json)
records the exact scope.

Two forecasts failed. We expected at least one end-to-end failure
for plain. There were none. We also expected a true warning from
the difference between plain and project gas ratios. There were
33 true negatives and no positive cases. This panel cannot establish
the warning's sensitivity.

### What the prime gas adds

In [Hartnoll and Yang's model](https://arxiv.org/html/2502.02661v2)
the same automorphic data describe a modular state, wave nodes and
a conformal primon gas. We compared $L(s)/L(5/2)$ at $7/2$, $9/2$
and $5/2+it$ for $t=1,5,20,50,100$. The [folded wave](GAS196.md)
passed all 231 ratios. Direct finite Euler products using either
eleven or twelve readings got **zero** states through all seven.
Even the best twelve-weight product's worst ratio error exceeded
.000112. The modular symmetry and reconstruction supply information
beyond bare multiplication. The results are numerical within this
model. They establish neither a minimum reading count nor an
observation of a physical black hole.

### Numerical checks

The [reference code](reference198.py) computes waves from six-place
spectral seeds separately from the prime reader. Two direct PARI/GP
integrations use the second collocation solution through term 47.
Ratios and zeros share quadrature samples in each integration. The
second mesh is primary. Both give identical pass counts. The largest
first-three discrepancy between the comparison wave and the direct
reference was $1.46\cdot10^{-5}$. Between integration rules the
largest zero difference was $3.83\cdot10^{-8}$ and the largest
relative gas change was $9.29\cdot10^{-8}$, near the $10^{-7}$
reference check.

A [post hoc 256-bit check](t198_mesh.json) repeated the largest
zero and gas discrepancies and the primary observer's worst
fourth and gas cases, states 27, 33, 2 and 28 respectively. The
largest change from mesh two was below $8\cdot10^{-15}$ in zeros
and $1.6\cdot10^{-14}$ in gas ratios. The original scores stand.
These checks are numerical. The independent finite sine audit
verified 420 zeros on 1,804 interval leaves per method, referring
only to quantized sine sums through $t=12$.

### Computation per 33 packets

| Observer | Measured weights each | Global kernel products | Local evaluations | Local kernel products |
|---|---:|---:|---:|---:|
| Twelve or drop | 12 | 877,113,216 | 868 | 28,755,972 |
| Plain | 11 | 879,018,687 | 1,177 | 38,992,833 |
| Project | 11 | 879,018,687 | 671 | 44,459,118 |
| Inner | 11 | 882,041,184 | 796 | 52,741,368 |

The counts charge each method separately. Twelve and drop share a fit.
Plain and project share a global sweep. Each joint local evaluation
uses two columns. Inner spent 3.19% more total search products than
twelve. This measure excludes forming the spectra and wave reconstruction.

## Where should the Compass measure?

![Median parameter error is smallest at .015 with joint estimation. Median weight error is smallest at .025.](spacing198.png)

This [follow-up](SITES198.md) uses the same 33 states, after the
primary parameter results were known. We kept the original plain
global starting points and varied the local spacing only.
[All eight trials](sites198.py) at nine sites each cost 7,650
ordinary and 5,849 projected local evaluations in total, plus
computing sensitivities. The .020 trial reproduced both original
fits exactly.

* With spacing .005 the plain estimate recovered $r$ within .0001
  on all 33. At the same spacing, the joint fit recovered 37 within
  .01 on just **3**. The unmeasured term can be weak enough to
  ignore for one task and too weak to estimate for another.
* At .040 the raw 37 response was strongest for every packet.
  Plain missed all 33 parameter targets and hit its shift boundary
  26 times. Joint estimation still passed both targets on all 33,
  contrary to the prediction of at least one joint miss.
* The observer estimated how input rounding and omitted primes
  41, 43 and 47 would affect each answer. It chose different
  spacings for the two tasks on **26/33** packets. Both choices
  improved the corresponding absolute error over maximum response
  on every packet. Reusing the parameter choice for the weight
  would have missed five weight targets.

| Local selection | Median parameter error | Median weight error |
|---|---:|---:|
| Strongest signal, always .040 | 6.37e−6 | .001039 |
| Original .020 | 1.86e−7 | .00016675 |
| Best fixed by median, .015 and .025 respectively | 1.33e−7 | .00003848 |
| Separate sensitivity choices | 8.99e−8 | .00003848 |

For the weight, selection chose .025 on 31 packets and .030 on two.
It tied the best fixed median. For the parameter, it beat the best
fixed median by a factor of 1.48. All settings were chosen using
a .020 joint estimate as the anchor. The sensitivity estimates
assume a local model of independent perturbations. This comparison
does not establish universal optimality.

**Next prospective test.** Freeze those two choices on the next
unopened band before examining its states. Compare against fixed
.015 for $r$, fixed .025 for 37, and a single .020 fit. Keep the
same root and gas checks. Count the anchor and both new local fits.
A policy that only wins for $r$ should pay for adaptation only there.

## Replay

Use the Lab's managed disk-backed cache and temporary directories,
one BLAS thread, Lean 4.35.0 via `THOUGHT_LEAN_BIN` and PARI/GP
2.17.3 via `PARI_GP`. Run below from this directory. For regeneration
use `--write` followed by `--check` at each numerical stage and
preserve the recorded order. The mesh and site studies are follow-ups.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B reference198.py panel --check
python3 -B forecast198.py short --check
python3 -B forecast198.py long --check
python3 -B forecast198.py combine --check
python3 -B diagnose198.py predict --check
python3 -B verify198.py --check
python3 -B reference198.py wave --check
python3 -B forecast198.py match --check
python3 -B forecast198.py fourth --check
python3 -B reference198.py direct --gp "$PARI_GP" --check
python3 -B score198.py --check
python3 -B diagnose198.py score --check
python3 -B sites198.py fit --check
python3 -B sites198.py score --check
python3 -B mesh198.py --gp "$PARI_GP" --check
MPLBACKEND=Agg MPLCONFIGDIR="$XDG_CACHE_HOME" python3 -B figure198.py --check
python3 -B -m unittest -q test_choice test_joint test_counts192 test_194 test_196 test_198
```

The figure byte check uses the installed Matplotlib and fonts.
[The tests](test_198.py) check the 512-term affine dependence at
the coefficient level exactly. Comparing sums of compacted spectra
allows a floating-point difference of 64 machine epsilons.
That allowance applies only to the synthetic arithmetic regression.

carrier: catalytic_tape
geometry: distinguish state identification from precise recovery of its defining parameters
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B score198.py --check
hardware dependency: none
