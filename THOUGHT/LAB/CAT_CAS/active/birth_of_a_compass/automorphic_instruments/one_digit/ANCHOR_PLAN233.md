# Can two readers share one orientation without sharing their angles?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh instrument233.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights and align the sign of a split prime pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: orientation transfer and angular costs in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes

### Frozen question

At real part six, equal positive height .05 and an angular cap of 632,
can a reader with four pairs estimate the three [original weights](BAND232.md)
to .03? Can a second reader share the convention for conjugate primes
with one bit and take that convention to other primes on other states?
The common gain is unknown. Individual magnitude errors obey
$|Y-Z|\le10^{-5}Z$. Assume real local coefficients in $[-2,2]$.
These are calibration experiments on the supplied product branch.

The [three-magnitude obstruction](certify233.json) and the
[four-pair design](instrument233.json) precede all new samples. Selection
of sites and tuning on this model were exploratory. Alice uses only
$n=\pm68,\pm196,\pm240,\pm396$. Bob uses no such magnitude at either
height. The two readers and the producer share the prime names and
the magnitudes of indices. Bob may have the opposite sign convention,
fixed for all observations. This tests relative orientation under
one global reversal. Neither side learns a general permutation.

### Registration and grading

1. Use the commit adding this note to seed 48 [Gaussian lattice](panel233.py)
   products with powers 580 to 768 by fours and the previous frequency
   and gain mapping. Enclose each log reading within $3\cdot10^{-7}$
   including the infinite tail. Also replay the [six previous Picard
   levels](PICARD230.md) in both lifted orientations. Score each group
   separately. Their spectra are familiar, their independent cosine
   references conditional, their producer numerical.
2. In each calibration trial share a single additional product of
   character power 4, frequency 1, gain 1. Use the reflected standard
   of power -4 separately. Power and frequency both zero give a symmetric
   refusal control. Generate each by a lattice sum. Alice sees her eight
   readings and emits only the sign of the norm-five difference.
   Bob uses $3237(\log Z_{-4}-\log Z_4)/2$ on his own two readings
   at .05. Use three times the respective gap error as a margin so
   the sign remains certifiable under any allowed perturbation.
   If either side refuses, issue no aligned answer. Otherwise multiply
   their signs once and use the result on every subsequent contrast.
3. Run both possible global orientations, retaining [raw and aligned
   forecasts](blind233.py). Bob estimates the difference between the
   weights for $p$ and $\bar p$ for $p=2+i,3+2i,4+i,5+2i$ at heights
   .05 and 1. The weak report requires a clean magnitude above its
   full error bound $E$. The stronger report requires clearance above
   $E+\|q\|_1\operatorname{atanh}(9.5\cdot10^{-6})$. That margin
   covers *every* individual perturbation by division by $1+e$ with
   $|e|\le9.5\cdot10^{-6}$. The two heights use separate filters.
   Alice repeats the clean and four signed perturbations of the
   [previous trial](BAND_PLAN232.md) on her new readings.
4. Seal observations and predictions before evaluating labels. The seed
   is public, so this is a procedural separation. Compute fresh values
   analytically from the characters. Use the even inversion at radius
   22, grid 21 and heights .571 and .642 for the Picard comparisons.
   With $\nu=2+i$, $D_p=(x_p+x_{\bar p})/2$ and
   $A=\sqrt{1+D_{\nu^2}-D_\nu^2}$, compare with $2A$ at norm five
   and $2(D_{\nu p}-D_\nu D_p)/A$ otherwise. Reverse the signs on
   conjugate examples. Count agreement only for a definite reference
   sign, and keep intervals containing zero open. Score Alice by the
   farthest endpoint for all five arms, once per coordinate.
5. Test that both calibrated orientations and either asymmetric
   standard agree, and every issued sign is correct. Report abstentions
   even with zero errors. Score raw reversal and the deliberate control
   using a stale bit after a frame change. These paired controls add
   no independent states. Check error envelopes including one tick of
   output rounding. An inconclusive or failed comparison stays recorded.

carrier: catalytic_tape
geometry: disjoint angular indices and a shared asymmetric Gaussian product
tape-native loop: read calibration logs, send a sign, freeze the frame and predict fresh conjugate differences
repro: bash ../compass_cpu.sh instrument233.py --check
hardware dependency: none
