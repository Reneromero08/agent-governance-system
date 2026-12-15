# Make a midpoint decision from a tape outside the nominal case

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick263.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Prior test](JET263.md) / [Model](GAIN263.md)

## From diameter to a reported point

The 308-site universal diameter is 61.192095 millionths.
Keep the same prices and measurements. Use only controls
inside the constructed 139-coordinate family already used
for the lower bound. No new spectral data. Test a constructive
decoder on two new analytic vectors of error-bounded changes,
plus an exact common translation of one set of integers.
Use nonzero, unknown gains. Give the observer only the
ordered 308 integers, the baseline definition, schedule and
the sealed uniform theorem. Use 63 bits per integer within
the existing range. Seal the reader before generating these
control transcripts. Bind by a digest. No dependence on a
label, generating vector, reference root, delivered noise or
gain. The formulas of the challenges are known to the designer.

Generate each vector and its bounded log perturbations with
independent pseudorandom signs from fixed seeds 263017 and
263033, each prime change of magnitude 3/4 or 1 in units
of the allowed change. Use sensor noise of 99 percent of E
before integer rounding. Use log offsets 3/8 and -5/8.
Add 1/2 to one whole rounded column as a separate control.
Verify actual sensor errors including quantization at every
site. These controls are deliberately off the nominal tape.

Center log readings before converting to floats. Fit a linear
surrogate inside the coordinate cube with a free constant,
then recheck it against every strip with interval arithmetic.
Allow the old log tail and half-tick reserve. The surrogate
does not have to reproduce the physical measurements exactly.
Evaluate its midpoint from the order-ten log residue series
at radius .2 and certify the remaining tail. Allow two ticks
of 1e-12 for the center including rounding. Refuse if any
guard fails. Charge 80 bits for the local two-coordinate
output plus a status bit. A fixed upper radius is public.

Expect three acceptances, identical point and surrogate on
the translated column and an error below the frozen
62.025793 millionths in each case. Freeze the responses,
then independently enclose both roots of each actual wave
with the old direct polynomial checker. Keep failures.
This tests the radius of a particular decision. The diameter
lower bound only implies half as much for point estimation.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh pick263.py --check
hardware dependency: none
