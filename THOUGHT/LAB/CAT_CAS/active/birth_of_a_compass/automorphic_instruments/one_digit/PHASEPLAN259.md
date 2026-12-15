# Study 259 supplement. Recovering a complex wave from magnitudes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh phase259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

The user asked specifically about the complex plane after the
two price tables and stress predictions were sealed. Keep them
unchanged. Add a separate blind output and an analytic extension.
Fix the normalized finite sum
$F(s)=1+\sum_{n>5}(C_n/C_5)(n/5)^{-s/2}$ with $s=\sigma+it$.

* Push the existing 620 error intervals through the exact lift.
  Bound the complex error for every real time at each real part,
  and the phase error in radians wherever separation from zero
  permits. Report the global sufficient .03 modulus-of-error
  and .03 radian boundaries for depth 27 between .5 and 7. The
  phase bound may use a measured local lower bound on magnitude.
  Keep global and local answers separate. Record abstentions.
* Reconstruct from only the 10,240 real log readings at real part
  seven. Reuse the seven registered short cases and their two
  attacks in both directions plus the clean case. Verify input
  hashes against sealed259.json. No changes to sites or price.
  Forecast both components at real parts .5, 1, 2, 3, 4, 5, 6,
  7 and 8, at times 0, ±.435, ±73.125, ±8908.25 and ±10000.125.
  Seal results before checking by separate Gaussian products.
  Score all errors, including abstentions. Time zero at seven
  overlaps the magnitude query and is a control. Other imaginary
  coordinates are off the base grid.
* Independently test a conjugate and an equal displacement of
  both outer weights. Check which ambiguities survive even complex
  data. No claim about the infinite series, its zeros or the
  critical line of an automorphic function. No new spectral bands.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh phase259.py --check
hardware dependency: none
