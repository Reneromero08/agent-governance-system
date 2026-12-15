# Freeze the sparse midpoint protocol and a separately decoded certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pick264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Initial plan](PLAN264.md) / [Sealed design](angle264.json) / [Reference reader](PICK263.md)

## Frozen transmission

Use the 103 time sites sealed at cbe32f2ba. The sixth price row
is oriented at 3 pi / 256. The schedule sends a nine-bit count
and 14 bits per time. The certificate sends the four-bit extra
row count, eight bits per added direction, then one bit per
site per row indicating nonzero prices and 40 signed bits per
nonzero price, with fixed denominator 10^12. Five base directions
are public. Rebuild every strip, both amplitude bounds, the
entire polygon, the six log terms and the remainder from that
message. Check all widths before reading a waveform.

Give the reader one ordered 63-bit-per-site log column. No
seeds, offsets, labels, signs, hidden coefficients or displaced
roots are reader inputs. Use the old centered fit, check it
in the coordinate box and relaxed strips, and restore the tape.
Expect all three replies to pass, the translated pair to
produce identical surrogates and replies and the two different
waves to be inside the public 62,025,143-tick point allowance
(62,025,141 for diameter plus two rounding ticks). The answer
uses an acceptance bit and two signed 40-bit local coordinates
in trillionths, all zeros on refusal. Keep refusals.
Check the price, tapes and answers for an exact codec round trip.
Report exact and individually byte-padded field counts. Hash
bindings are audit metadata outside the measurement protocol.

Use the seeds and gains of PLAN264 with the sensor perturbation
and rounding formula of PICK263 (99 percent signed noise before
rounding). Among those controls keep both spectral dimensions,
with no sign or quadrant restriction. This forecasts a safe
point on each challenge. The worst-case diameter calculation
already quantifies all compatible sign patterns. The reader is
allowed to abstain if numerical fitting or verification fails.
The test does not promise universal success by a floating solver.
Seal the reader before writing the columns. Commit the columns
before the answers. Grade only after both are fixed, by direct
verification of all log magnitudes and enclosures of both
displaced zeros without using the fitted surrogate.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh pick264.py --check
hardware dependency: none
