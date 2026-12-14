# Will subtracting four primes’ harmonics help on Maass waves?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh peel227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Registered before wave production

Use all seven odd level-one states in the existing [public input manifest](../inputs.json),
IDs 1, 2, 4, 5, 6, 8 and 10. The Lab used these forms in earlier
small experiments. The dense measurements and this intervention have
not been scored on them. No substitution, trimming, resampling or
model selection by outcome. The previous 34 simulated products do
not count as validation.

* The producer gets the normalized odd symmetry, level and spectral
  parameter only. Recover Fourier coefficients by modular reflection.
  Construct the grid via the completed function and its functional
  equation. No archived Fourier coefficient or Euler product can be
  used to make a reading. Use interval arithmetic and disclose all
  assumptions. Require an absolute log error at most $10^{-12}$ per site.
  Charge a missing form or unresolved interval as a failure.
* The observer gets only the ordered logs of normalized magnitudes
  from each anonymous packet. Use the same 31,678 sites and order-six
  filter as in [the original design](SHARED_LOG.md). Fit 2, 3, 5 and 7
  from that same grid. Freeze those four estimates. Remove **all**
  higher harmonics of those primes once by subtracting each log local
  factor less its fundamental. Leave the constant normalization alone.
  Keep all raw estimates too. Controls remove only 128 or only 125.
* Commit predictions before extracting comparison rows. Use the
  separate [Zenodo release](https://doi.org/10.5281/zenodo.15490636)
  to grade all 38 primes through 163 with a half-unit in the sixth
  decimal as an allowance. Use the higher precision Fourier tables
  behind the spectral parameters for finer paired differences only
  after checking agreement. That comparison shares a source with the
  input parameters and is not a second independent state validation.
  The separation is a procedure that can be replayed, not secrecy.

## Predictions and possible failures

Primary test on unperturbed readings. Require the four-prime correction
to reduce peak absolute error at 127 by at least **10 times** across
the seven states, with improvement on at least **6 of 7**, and retain
absolute error at most .03 for all 266 estimates. Check this with the
independent six-place allowances, using the smallest possible raw
peak and largest possible corrected peak. Test the old 80.6 ratio
separately. Report the actual worst prime before and after, including
any regressions. No change to the original analytic guarantee.

Report the same comparisons for 17, 31, 79, 83 and 127, as well as
the full set. A near neighbor can fall near a zero of the response.
Expect a weak effect at 79 and 83 on the full grid since
$80\log(81/p)$ is near an integer. As a separate intervention use
only the prefix with width 20 (7,918 readings), where the response
should be much larger at both. Predict larger **corrections** there,
without assuming each one helps. No claim about primes beyond 163.

Two secondary full-grid stress tests bias the relative readings by
9.999 ppm in either direction according to the sign of the 127 cosine.
Re-estimate the small primes from each perturbed packet. Expect a
smaller advantage and test for reversals. Do not pool these correlated
variants with the clean data. Report how often absolute error improves,
worsens or moves by at most $10^{-9}$ on the fine comparison. Report
controls and failures even if the primary test fails.

carrier: catalytic_tape
geometry: joint recovery from one set of log magnitudes, with and without prime-power terms
tape-native loop: reconstruct, hide the source, predict, seal, compare
repro: bash ../compass_cpu.sh peel227.py --check
hardware dependency: none
