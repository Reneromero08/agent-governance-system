# A separate check on biased readings and nearby powers

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bias228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This addition follows Neon's questions after [the five-form plan](PLAN228.md).
That plan, cohort and primary scores stay fixed. The additional tests
are registered after checking conditioning on the first spectral seed
and before generating any new wave grid or opening grades.

* Estimate the spectral parameter from six-place seeds using modular
  symmetry. Report the initial offsets, and test whether the unused
  modular equations would permit substituting a parameter shifted
  by $10^{-7}$ or $10^{-5}$. A displaced value does not automatically
  describe a different physical state. Report how the original
  four-prime rule transfers to the refined waves.
* On the full grid compare the raw projection, removing higher
  harmonics of 2, 3, 5 and 7, and removing them for all 38 targets
  through 163. Use the same raw estimates as inputs to both
  subtractions. Report 31, 47, 53, 79, 83, 127 and the upper edge
  163, even when unfavorable. Break out individual contributions
  from 49, 81, 121, 125, 128 and 169 at the selected targets.
* Compare the four-prime correction at 127 under opposite signed
  0.01 through 10 ppm perturbations aligned with the 127 cosine.
  Predict that at 10 ppm each form will have opposite outcomes and
  that at 0.01 ppm both signs will help on every form. Distinguish
  the first individual reversal from the worst error over the
  panel. Report the signed errors. Locate crossings by bisection.
  Estimate the small primes again at every bias. Any claimed
  continuous guarantee needs a separate argument.
* Compare the corrected estimate with the independently calculated
  Hecke intervals before opening the six-place table. Use the
  earlier clean error allowance of .000014932 at 127 and expect
  agreement on clean data and disagreement for both 10 ppm arms.
  This checks compatibility with a clean channel. It cannot assign
  fault without further assumptions.
* At 2,000, 8,000 and 31,678 consecutive sites compare the raw
  and four-prime peaks at 127 with a uniform, Hann and four-term
  Blackman-Harris window. Include the original convolution where
  available. Center windows on the mirrored two-sided transcript.
  Use a real coefficient and reciprocal roots within the region of
  convergence. Abstain
  if a fitted small coefficient has magnitude above 2.5.

carrier: catalytic_tape
geometry: paired signs, window responses and independently refined spectral coordinates
tape-native loop: estimate, subtract, seal, compare the two signs and retain individual failures
repro: bash ../compass_cpu.sh bias228.py --check
hardware dependency: none
