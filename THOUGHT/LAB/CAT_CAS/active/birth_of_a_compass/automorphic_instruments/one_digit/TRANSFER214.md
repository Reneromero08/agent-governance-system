# Can the prime product repair a sparsely sampled wave that then selects a prime cutoff?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band214.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Before generating the 214–216 panel

Use the odd level-one Maass model and the [212 admission and
matching protocol](TRANSFER212.md) translated by two. The
[previous stopping test](PLACEMENT212.md) found a wave estimate
expensive enough to solve the gas task in its own right. This
time pay for fewer heights. Test whether the prime weights can
repair the wave and whether that wave can guide the product.

A pilot on old 212 packets 0, 6 and 25 suggested that sampling
every fifth height still works, while every sixth loses the
$t=100$ ratio and every seventh loses 50 and 100. The pilot
looked at the original and refitted weights. The following
adaptive spacing, correction and transfer test are frozen before
any 214–216 observations.

## Custody and costs

* Translate both matrix searches and the scalar search. Include
  the union, require at least ten states, full scalar coverage and
  no flags. Preserve every admission. Use the 216 ceiling, search
  from 8, eleven public weights through 31 rounded to integer
  millionths, the original .020 and .010 sweeps and the registered
  eight-step edge-only [repair](EDGE210.md). No floor or state
  label goes to the observer. Charge the initialization and failed
  trials and preserve any abstentions.
* Retain the unmodified dense signal and the 46-pair extension.
  Use the single [1.08 design](SHIFT212.md) of 61 final pairs,
  224 modes and the unit penalty beginning at 109. The adaptive
  wave uses its fitted parameter $r$ including the final shift
  and its Hecke coefficients through mode 47. Use the same contour
  with 1,216 nodes. Measure savings by heights and kernel entries
  for the wave alone. Building the full baseline and diagnostics
  is separate work. No end-to-end speedup is presumed.
* Commit all forecasts, all choices and the first three zeros
  before computing the 72-term comparison wave, supplementary
  Hecke reference grids or direct integrations. Commit reciprocal
  first-three matches at .03 before opening the fourth zero. Keep
  the .001 fourth-zero check against both independent meshes and
  the resolved count audit. Use the [same GP rules](band208.py)
  and an uncached reverse replay. Count reference faults, missing
  predictions and unresolved counts against joint successes.
  This is a numerical test of the model. No new physical data.

## Predict the error before seeing the wave reference

The positive log-height samples represent an odd extension.
For spacing $h$, the frequency period is $\Omega=2\pi/h$.
A shifted Mellin frequency $s-i\Omega$ has exactly the same
phases on this grid. Define

$$
C(s)=\frac{\pi^{s+1}}
{\Gamma((s+1+ir)/2)\Gamma((s+1-ir)/2)}, \qquad
P_m(s)=\prod_{p\le m}(1-w_p p^{-s}+p^{-2s})^{-1}.
$$

The primary design takes $\Omega=r+103$ and $0\le jh\le3.75$
including the origin. Use the same odd Mellin sum and gamma
normalization at the seven sites relative to $s_0=2.5$.
At $s=2.5+100i$ the first negative shift lands at imaginary
part $-r-3$. Predict one complex error term

$$
A_m(s)=\frac{C(s)}{C(s-i\Omega)}
       \frac{P_m(s-i\Omega)}{P_m(2.5)}.
$$

Subtract $A_{157}$ only at this last site. Leave all other
ratios and the normalizing moment untouched. Treat this as
an approximation. The folded term need not be the only
source of error. Also report no correction, adding instead
of subtracting, a unit ratio in place of the product, and
a product only through 31 using the same fitted weights.
Keep a separate uncorrected control using stride 5, 6 or 7
times $15/4096$, the same refit and the same cutoff in log
height. For each predict a loss at absolute imaginary part
$t$ when $\Omega-t<r$. Score a loss as relative error at
least $10^{-5}$ on either mesh.

## Success and failure conditions

1. Expect every admission to match reciprocally, pass the
   count and fourth-zero checks, and pass the original dense
   gas test at relative error strictly below $10^{-5}$.
   Independently expect recovery at .03 of every hidden
   prime weight from 37 through 157, and at least one miss
   at 163. Use the two original coefficient vectors through
   47 and above that a 232-mode modular solve and two
   projections of the initial references. Require rank 231,
   residual at most $10^{-6}$, through-47 gap at most
   $10^{-5}$, and spread at most $10^{-6}$ on the new
   comparisons. Report any violations separately.
2. Expect the adaptive design to need at most 192 heights
   versus 1,025. Before correction only the final gas site
   should fail, on every packet. Predict the three stride
   controls lose exactly the sites given by the rule above.
3. Expect subtraction through 157 to restore all seven sites
   on all states within **0.25 parts per million** on both
   meshes. Expect the largest final-site error to fall at
   least 1,000-fold, beat the through-31 correction, and
   increase under sign reversal. Report the fraction of
   individual wins and every missed premise. Keep the dense
   and uncorrected arms as separate controls.
4. Keep the ten consecutive candidate product cutoffs from
   109 to 163. For each guide choose the earliest minimum
   of the worst of the seven relative errors against that
   guide. The primary guide is the adaptive corrected wave.
   Predict that it beats the best common cutoff and misses
   at most one available success relative to a per-packet
   oracle restricted to those same products. It is allowed
   to use its fitted weights through 157 before choosing a
   shorter output. Charge all ten products. This is a choice
   of approximation, not a saving on the number of primes read.
5. Use the [wave transfer bound](WaveGuide.lean) at both
   0.25 and 1 part per million without consulting targets.
   For guide minimum $g$ compare $(1\pm e)g\pm e$ with
   $10^{-5}$. Predict the smaller allowance makes correct
   decisions for at least 90% of all admissions with no
   false acceptances or exclusions. Record open intervals,
   failed premises and all costs. No unconditional error
   guarantee is claimed. A successful product cannot count
   as verification of the weights used to construct it.

Any change after seeing the panel is a follow-up. Keep
the first attempt and its denominator.

carrier: catalytic_tape
geometry: spectral folding, prime correction and finite product selection
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh band214.py panel --check
hardware dependency: none
