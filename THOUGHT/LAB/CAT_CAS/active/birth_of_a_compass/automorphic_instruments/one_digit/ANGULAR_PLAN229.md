# Can a fourth reading expose the third prime, and can eight withstand the full tail?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh budget229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes

### Lock before making comparison products

Continue the [previous pair](SPLIT228.md) with $n=12$, $\sigma=6$,
unknown positive common gain and free real local weights in $[-2,2]$.
All site numbers below multiply $\pi/(60\log\sqrt5)$ to give the
imaginary height $t$. Use the same first three readings 0, 40, 80.
The target order is $1+i,2+i,2-i$. Accuracy is .03 absolute for each.
The reports may err by 10 parts per million relative to the report.

The design used log frequencies and allowed coefficient ranges, the
old collision, and a search over spacings before registration. The
[conditional error budgets](budget229.json) were computed in advance.
These are predictions for the analytic model. No lattice cases have
been generated or selected. No performance claim rests on a random
sample of the physical spectrum.

* With just the three factors, compare the previous fourth site
  60 with a full return at 120. Both should work uniformly. The
  return should have a smaller worst-case upper bound, below .0021.
  Record counterexamples when moving the fourth site to 840 and
  when introducing an unknown prime 3 at the four original or
  return sites. These adversarial cases are constructed examples.
* For the complete Gaussian Euler product allow all the other
  weights to vary. Keep 0, 40, 80, 120 and add 286, 572, 858,
  1144. Simultaneously estimate 3 and $3\pm2i$ as nuisance
  coordinates. Predict a bound below .028 for **the three targets**.
  Report the weaker seven-site calculation too. Failing to certify
  seven will not establish a lower bound of eight.
* Use 48 held-out products of two Gaussian Hecke character
  $L$-functions, summing both on the lattice with a rigorous
  numerical tail. Use the commit introducing this file as the
  seed. For index $j=0,\ldots,47$ take SHA-256 of the raw commit
  identifier followed by byte $j$. Set $\ell=4(j+1)$,
  $\tau=(1+(\text{first two bytes big-endian}\bmod 4096))/32$
  and gain $2^{(\text{third byte}\bmod17)-8}$. The two sums
  have angular indices $12-\ell,12+\ell$ and heights $t-\tau,t+\tau$.
  They have absolutely convergent Euler products. They are not
  presented as cuspidal Bianchi eigenfunctions.
* The subset with only four readings must run the three-factor
  estimator on these same products. Predict at least one error
  over .03. With all eight, require 144/144 estimates within .03
  on clean reports and separately in each of the two 9.5 ppm
  perturbations aligned with the row of $2+i$. Allow at most
  $3\cdot10^{-7}$ absolute log error for the unperturbed reports.
  Recompute every fit for each perturbation.
* Seal the [readings generator](lattice229.py), the [observer](angular229.py)
  and the [budget](budget229.py) here first. Seal all readings
  and forecasts in a second commit before generating grades.
  The estimator receives only the eight logs in their prescribed
  order and the common measurement model. The seed is public.
  This is an auditable procedural separation.

carrier: catalytic_tape
geometry: height shifts that hold a split pair fixed and additional measurements for unrelated modes
tape-native loop: predict with bounds, construct from lattice sums, freeze responses, compare to local character values
repro: bash ../compass_cpu.sh budget229.py --check
hardware dependency: none
