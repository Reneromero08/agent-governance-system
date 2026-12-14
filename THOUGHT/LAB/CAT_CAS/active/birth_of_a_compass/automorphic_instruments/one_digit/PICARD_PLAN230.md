# Can an odd Picard wave predict the coefficients of its even companion?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh produce230.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict Hecke weights from the opposite reflection sector
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard cusp reconstruction from published spectral seeds
OFF-FRAME: estimates individual coefficients under a fixed orientation convention

### Calibration and holdout

Start from [Aurich, Steiner and Then, table 1](https://arxiv.org/pdf/gr-qc/0404020#page=18).
Use all seven entries in the G column in table order. The first,
17.45131992, is a pilot. Its wave, estimates and even check were
visible during development. Exclude it from every primary count.
Hold out 20.70798880, 22.96230105, 23.88978413, 25.72392169,
25.91864376 and 27.14498438. The fifth published G entry is the
Gaussian example in [De Clerck, Hartnoll and Yang, Fig. 4](https://arxiv.org/pdf/2507.08788#page=25).

The test compares numerical reconstructions at the same published
spectral seeds. It assumes a paired normalized cuspidal Hecke family
with real bounded unramified coefficients and the eigenparameter
within $10^{-7}$ of each printed value. It will not certify spectral
existence or uniqueness. Both programs use python-flint for Bessel
evaluations. They share no computed wave samples or fitted parameters.

### What to lock

1. Commit this file, the [odd solver](picard230.py), [producer](produce230.py),
   [observer](predict230.py) and [even reference method](even230.py)
   before evaluating the six held-out modes.
2. From odd G alone, solve for the sine coefficients normalized at
   $\nu=2+i$. Obtain the two Hecke branches via the reflection and
   translate identities of [Appendix C](https://arxiv.org/pdf/2507.08788#page=36).
   Choose $c_\nu>c_{\bar\nu}$ as the primary convention. Sum complete
   disks through radius 68, one Gaussian integer per unit orbit.
   Use angular index 12, real part six and exactly the eight heights
   of [the earlier experiment](ANGULAR229.md). Commit only the ordered
   log readings and provenance. Also record the conjugate branch and
   the pure odd difference as controls. Multiply each magnitude by a
   common gain within its transcript.
3. Use [the existing observer](angular229.py) at revision 60f45422
   unchanged, including the two opposite 9.5 ppm perturbations on
   the primary readings. Record four-site and raw odd controls and
   the eight-site conjugate fit. Commit the forecasts before doing
   any even D inversion on the six modes.
4. Use D cosine symmetry with $D_1=1$ and one inversion on two grids.
   Bound $D_{1+i},D_\nu,D_{\nu^2}$ directly. Compare forecasts to
   the intervals for
   $(D_{1+i},D_\nu\pm\sqrt{1+D_{\nu^2}-D_\nu^2})$ in the fixed
   orientation. Reverse only the last two grades on the conjugate
   input. Classify a pass only when the entire interval is within
   .03 of the prediction. Report failures and undecided cases.

### Predictions

* Both the primary clean and conjugate estimates should pass 18/18.
  Each primary perturbation should pass 18/18. A minimum of one
  primary clean miss should occur with the four-site fit and at
  least one with the eight-site fit applied directly to the pure
  odd signal. All comparisons concern the same six levels.
* The unknown orientation is physical information lost by the
  normalized odd wave. Exchanging the two lifts reverses the
  difference, preserving every odd magnitude. Show whether their
  target intervals are disjoint by more than .06. The convention
  fixes an ordering and supplies no evidence for a preferred label.
* Check the numerical construction again using different heights,
  basis cutoff and Fourier grids. Request maximum log discrepancy
  below $10^{-7}$ at fixed radius, and compare to a larger radius.
  Check the translation and multiplication laws on unused modes.
  Bound the ideal Dirichlet tail separately under the coefficient
  assumption. Treat numerical grid agreement as a diagnostic.
  No floating-point reconstruction is presumed accurate to 10 ppm.

The eight log magnitudes count the inputs to each final estimate.
The solver requires many more spatial samples. The target is the
angular gas of a chosen Hecke lift at $\Re s=6$. The odd physical
combination and the critical axis $\Re s=1$ are distinct observables.

carrier: catalytic_tape
geometry: even and odd projection of conjugate Hecke eigenforms in hyperbolic three-space
tape-native loop: fit the odd wave, seal angular readings, forecast without labels, challenge from the even wave
repro: bash ../compass_cpu.sh produce230.py --check
hardware dependency: none
