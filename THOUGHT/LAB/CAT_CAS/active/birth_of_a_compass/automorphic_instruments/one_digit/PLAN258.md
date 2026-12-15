# Study 258. Predict the cost of a thinner packet

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh thin258.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive and test the sample cost of recovering prime weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

[Previous guarantee](STABILITY257.md)

The open resource is the number of scalar readings. Hold the disk,
order 64, real part 7, common unknown gain, orientation X >= .2, log
noise 9.5e-6 / 2^b and .03 tolerances fixed. No new wave, band or
level. Work first on the same free Gaussian product class, where a
worst-case certificate can be checked independently of any Picard label.

## Freeze before generating the test cases

Reconstruct the ramified ladder from odd norms and eight direct
coordinates. Try 10,240 nonnegative sites at spacing .87 with one
centered trapezoidal cosine row per recovered coefficient. Prior
floating design work scanned spacings .83 through .90, grid lengths
including 8,192, 9,216, 10,240 and 12,288, and different tail cuts.
At .87 the rough proxy for the error budget of 733 used 126%, 101%
and 97% for the first three sizes. These were design estimates.
The unobserved test is whether a rounded positive majorant actually
proves the guarantee and the instrument survives separate grading.
Record failed certificates. Fallback lengths in order are 11,264 and
12,288, with no test-driven changes after sealing the forecast.

Predict 27 bits of extra precision at each site for the 74 inner
pairs including 5, and 31 for all 233 outer signed differences.
Price the outer mean message separately at 31 through 34. Count
every site, depth increment, side bit and gain. No free outer means.
Prove a minimum site count against adaptive choices and distinguish
it from the limit for a fixed sampling design. Do not claim a site
optimum unless the bounds meet.

## Grading contract

Seal the design, gain bounds, prime prices and decoder before scoring.
Generate deterministic independent full products 258001 and 258002
(the second at the anchor floor), conjugation, both signs of the
733 and 3701 obstructions and the ramified endpoints. Challenge the
decoder with gain changes and raw sign errors aligned to the two hard
frequencies at the advertised depths. Compare against separately
synthesized full coefficients, ordered labels and signed differences.
Count every abstention and mismatch. Check packet restoration and
replay the depth obstructions independently. Record floating errors
separately from exact-arithmetic bounds. Simulated products do not
establish existence of any automorphic state. Keep any diagnostic
using the frozen 76 levels separate and label it retrospective.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh thin258.py --check
hardware dependency: none
