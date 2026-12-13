# Can a correct fourth zero hide a wrong prime weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score_guard.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Yes.** With the narrower integration window, 23 of the 30
new states in 186–188 had an error above .01 at prime 47. All
30 still matched their waves and predicted the fourth zero within
.001. A wider window fixed every one of the 23 errors at .01.
The stricter prediction about .003 failed.

These are two registered tests and separate follow-ups in the
[conformal primon gas model](https://arxiv.org/abs/2502.02661).
The arithmetic reader got the first 12 state-dependent Hecke
coefficients through 37 rounded to six decimals and their prime
labels. It inferred the spectral parameter $r$, then solved for the
weights at 41, 43 and 47 from 17 modular reflection equations.
A second reader saw an independently constructed wave. Both
instruments know the same mathematical model. These tests say
nothing directly about measurements inside an astrophysical black hole.

## What counted as a success?

* Each [search](search.py) used two collocation grids and retained
  the rejection record. The first found 24 acceptable candidates
  from 24 minima. The [second](find186.py) found 30 from 31.
  The excluded minimum was below 186. The counts refer to this
  numerical catalogue. Completeness of the spectrum remains open.
* Estimate all three missing weights within .01 against the
  second grid, using **raw** outputs. Clip to $[-2,2]$ only when
  building the finite signal. A separate collocation replay
  supplies the label for 47. In neither panel did the two
  extractions disagree by more than $4\times10^{-7}$ at 47.
* Identify the state by a reciprocal, unique nearest match of the
  first three zeros within .03 in maximum norm. Predict the fourth
  separately. Compare with two direct PARI/GP integrations of the
  second grid, computed without forecast roots. Their largest
  discrepancy was below $1.8\times10^{-11}$. All numerical gates
  passed. These meshes provide numerical evidence and can in
  principle both miss the same close pair.
* End to end here means all three weights, identity and the fourth
  zero. The table uses .001 for the fourth. The primary scans give
  identical pass counts at .03. Testing the weight at 47 requires a
  separate channel, as the intervention below illustrates.

| Spectral band and method | All three weights | Identity and fourth | End to end | Worst fourth error |
|---|---:|---:|---:|---:|
| [184–186, ±192](results.json) | 18/24 | 24/24 | 18/24 | 4.54e−7 |
| [186–188, ±192](t186_results.json) | 7/30 | 30/30 | 7/30 | 4.16e−6 |
| [186–188, ±224](t186_results.json) | 30/30 | 30/30 | 30/30 | 5.79e−7 |

### A reliable count on a specified wave

A half-unit scan saw 278 sign changes. The [independent audit](audit.json)
found **298 positive zeros** on the 24 stored sine sums in $(0,12]$.
Nine coarse cells contained two crossings each. Two other cells
touching the origin contained a single extra zero. In all, nine
states were undercounted. Five lost their match. The curvature
test recovered all 24 matches. Its local version screened with
1,246 readings versus 2,417 globally, a 48.45% reduction. These
counts exclude the known central zero and the work of refining
individual brackets. Total CPU cost also includes the arithmetic
needed for each reading.

The [proof](THEORY.md) and [integer checker](check_guard.py)
explain when a count is warranted. All 3,663 leaf inequalities
on the first panel passed. The second panel had 1,593 verified
leaves and 371 positive roots **per reconstruction**, with no
undecided cells. These counts apply to the particular rounded
sine sums. The much simpler 1/32 scans also succeeded on the
first panel, with no extra queries from the earlier parabolic
probe. This panel therefore gives no new evidence about that
probe's ability to fix a miss.

On a [separate replay](development.json) of the [old miss](../hidden_47/README.md)
both close roots were found, with all four errors below $8.6\times10^{-7}$.
The new construction also changed the wave slightly. One root
moved across the old sampling boundary. This replay alone cannot
separate the effect of the scanner from that of the wave model.

### A window chosen after a failure, tested on new states

The 184–186 prediction required at least 95% recovery of the three
weights. All 24 passed at 41 and 43 but six missed at 47, with a
worst error of .02950. No original fit flag fired. In an
[exploratory refit](window_scores.json), doubling point density at
±192 still gave 18/24, while ±208, ±224 and ±256 gave 24/24.
Changing to ±224 moved the estimate at 47 by more than .01 on
five of the six misses and on no other state.

We [froze the comparison](TRANSFER.md) before searching 186–188.
The wide fit starts within .01 of the narrow spectral estimate and
retains the original spacing of 1/8. Both use the same inputs. We
pay for both fits. Cases 28 and 30 raised the original fit flags
and stayed in the test.

| Integration for 186–188 | Within .01 at 47 | Mean absolute error | Worst error |
|---|---:|---:|---:|
| ±192 | 7/30 | .074464 | .760608 |
| ±192, twice the density | 8/30 | .074495 | .760663 |
| ±224 | 30/30 | .000906 | .003574 |

* A change above .01 warned on all 23 narrow misses and none of
  seven correct readings. This is an empirical classification from
  two computations. Agreement is compatible with a shared bias.
* Assuming wide error at most .003, distances up to .007 imply
  a safe narrow reading, distances above .013 imply a miss and the
  rest call for abstention. The reader made four safe calls, 22
  miss calls and four abstentions, with zero incorrect calls.
* The premise held on **28/30**, below the registered 95% target
  of at least 29. Both violations, cases 1 and 20, were classified
  correctly. Those two decisions lack the proposed guarantee.
  Both registrations retain their failed criteria. The
  [five Lean lemmas](NodeGuard.lean) and [FormalGen receipt](verification.json)
  cover rational implications, including these conditional decisions.

## What does the fourth zero actually test?

The registered [GP reference](streams186.py) caps the Bessel
argument at 288. With $y\ge1$ it includes terms only through 45.
It cannot directly test term 47. To check whether this was driving
the result we performed a separate [numerical intervention](visibility.json).

For each of the 30 second-grid states, extend the base through 46
using $a_{46}=a_2 a_{23}$. Include 47 explicitly. With $r$ and
all other terms held fixed, set its weight to −2, the extracted
value, and +2. These alterations are probes of one coefficient.
They need not correspond to other admissible Maass states.
Use Bessel cutoffs 352 and 384, 208 and 240 bits, quadrature
orders 120 and 144, and a fresh sign scan at spacing 1/192.
Every sampled sign margin exceeded the absolute perturbation
budget of that discrete integral. The two runs agreed on the
estimated displacement to within $3\times10^{-50}$.

* Changing the cutoff and adding both terms at the extracted
  weight changed the original numerical roots by at most
  $2.25\times10^{-26}$.
* Across the 120 roots, changing **only 47** from −2 to +2
  moved a root by at most $3.86\times10^{-31}$. No nine-place
  value changed. The smallest sampled absolute slope at a reference
  root was 1.62. The last digits compare numerical calculations
  in this controlled problem. Precision for the true L-function zeros would require
  controlling all the other approximation errors.
* An [analytic bound](THEORY.md) gives an amplitude change below
  $3\times10^{-28}$ for this column of the scaled integral at any
  real frequency when $0\le r\le188$. An initial attempt to
  evaluate arbitrarily small terms at all quadrature heights timed
  out. The analytic tail beyond the lower enlarged cutoff contributes
  less than $4\times10^{-45}$ to the single-column difference.

The [reflection equations](diagnosis186.json) also probe heights
below one. In the same exponential scaling, the strongest absolute
entry of their 47 column, including the 94 multiple, ranged from
.08089 to .08328 per unit weight. Even after projecting out the
41 and 43 columns the residual norm exceeded .0235. These are
different observables. Modular reflection exposes a distinction
that the first four zeros barely register.

## Can one more decimal recover the missing precision?

These checks were designed **after** scoring. Giving the solver the
second-grid radius brought the .003 count at 47 to 29/30. Giving
it that radius and the unrounded first-grid inputs reduced the
maximum error to .0000488. These are controls with extra information.

In a [separate replay](precision186.json) we inferred the radius
afresh from each packet and kept ±224. We also swapped which grid
supplied the inputs and which supplied the evaluation labels.

| Precision of measured weights | Within .003, first grid | Within .003, swapped | Worst error across both |
|---|---:|---:|---:|
| Six decimals each | 28/30 | 28/30 | .004047 |
| Seven on one selected input | 29/30 | 29/30 | .003770 |
| Seven on prime 2 alone | 30/30 | 30/30 | .001340 |
| Seven on all twelve | 30/30 | 30/30 | .000501 |

The selector perturbs each input by half a unit of the last place
in either direction while holding the estimated radius fixed.
It chooses the largest change in the fitted weight at 47. It
picked prime 2 on 18 of 30 states. It picked 5 on state 1, the
single miss in both directions. The eventual fit recomputes the
radius, so a fixed-radius sensitivity can overlook part of the
response.

Reversing the grids reuses the same states. The grids disagree
on 8 of 360 six-place inputs and 80 of 360 seven-place inputs,
including 11 of 30 seven-place readings at 2. The next question
is whether the advantage of the fixed choice survives on unseen
states and whether ranking by the response **after** fitting the
radius can improve on it at the same one-coordinate budget.

## Reproduction

[First protocol](PROTOCOL.md) was recorded in `ada2335f`, fits in
`435b3f4a`, triples in `b33fb4e2`, matches in `6805cbd9` and grade
in `5349f0e9`. [Second protocol](TRANSFER.md) was recorded in
`71880b40`, estimates and warnings in `9b86a9c9`, matches in
`eb971a99`, grade and proofs in `b5e6da3f`. The second protocol
and its helper header use the provisional filename `transfer.py`.
The executable is `grade186.py` to avoid shadowing the earlier
[60–70 module](../spectral_60_70/transfer.py). The frozen files
retain their original hashes.

Run from this directory with the Lab's managed disk Scratch
environment. Python 3.14.4, NumPy 2.3.5, SciPy 1.16.3, PARI/GP
2.17.3 and Lean 4.35.0 were used. Set `PARI_GP` to the executable
and `THOUGHT_LEAN_BIN` if Lean is outside the search path.
These commands check stored outputs without rewriting them.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_guard
python3 -B check_guard.py --check
python3 -B score_guard.py --check
python3 -B grade_window.py --check
python3 -B grade186.py grade --check
python3 -B verify_guard.py --check
```

To replay the numerical stages as well, run the following before
the short checks. Expect the GP integrations to take several minutes.

```sh
python3 -B search.py --check
python3 -B channels.py split --check
python3 -B profiles.py --check
python3 -B run_guard.py triples --check
python3 -B channels.py wave --check
python3 -B run_guard.py match --check
python3 -B run_guard.py fourth --check
python3 -B channels.py labels --check
python3 -B channels.py reference --gp "$PARI_GP" --check
python3 -B window.py --check
python3 -B development.py --check
python3 -B find186.py --check
python3 -B streams186.py split --check
python3 -B predict186.py fit --check
python3 -B streams186.py wave --check
python3 -B predict186.py match --check
python3 -B predict186.py fourth --check
python3 -B streams186.py labels --check
python3 -B streams186.py reference --gp "$PARI_GP" --check
python3 -B diagnose186.py --check
python3 -B precision186.py --check
python3 -B visibility.py --gp "$PARI_GP" --check
```

carrier: catalytic_tape
geometry: bounded curvature and hidden crossings
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score_guard.py --check
hardware dependency: none
