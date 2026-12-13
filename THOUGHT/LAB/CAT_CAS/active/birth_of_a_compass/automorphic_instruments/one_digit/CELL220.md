# Can restoring the known rounding cells repair a fitted weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cell220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Separate diagnostic on the 220–222 forecasts

The [original protocol](TRANSFER220.md) and all its fault
penalties stand. During the blind search I saw a cell fault
on packet 2. Its fit put the weight at 11 below the allowed
interval by about 0.0164 of a half cell. I have no independent
reference estimates or wave measurements for this band yet.
This diagnostic follows the warning. It does not earn credit
in the main score or affect its questions.

Take all emitted primary packets with an original cell fault.
Use the exact rounding interval for integer millionths,
$[(m-1/2)/10^6,(m+1/2)/10^6)$. For each violated coordinate
take the nearest boundary and move one binary64 step inward
from its rounded value. Check membership with rational numbers.

* **Clip.** Change just the offending input coordinates.
  Keep every hidden weight and the fitted location fixed.
* **Refit.** On each of the original three iterations,
  fix the offending coordinates to those same values and
  solve the original linearized least squares problem on the
  remaining columns. Keep the same start, scale, priors and
  data. No extra iteration or repeated selection of offenders.
  A new cell, rank or step fault is a failed repair.

Run both changes through the original corrected wave and all
ten products. Compare against the same meshes and independent
weight estimates after the main decisions. Record the
maximum error through 157, the error at 163, worst corrected
gas error, passing products and residual faults for each
arm. Report losses even if only the legal arm improves.
No hidden comparison may select the repaired fit.

I expect both methods to restore the input cell, keep all
hidden weights through 157 within .03 and the corrected
wave within 0.25 ppm. I predict a strictly smaller worst
error through 157 for the refit than for clipping on every
flagged packet. A tie fails. The clipping arm leaves hidden
weights exactly unchanged and checks whether fixing the
observation by itself changes the gas comparison.

carrier: catalytic_tape
geometry: independent comparisons of a constrained refit and a change to one observed coordinate
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh cell220.py --check
hardware dependency: none
