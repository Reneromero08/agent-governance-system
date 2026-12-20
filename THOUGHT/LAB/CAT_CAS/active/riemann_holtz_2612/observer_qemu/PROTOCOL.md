# Can fewer measurements reduce full reconstruction time?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B run.py --verify
Research-Gate: diagnostic preregistration only, no observed outcomes

One candidate. Recover the entire byte from the [Wall sensor](../OBSERVER_GEOMETRY.md)
with exact fixed point and dedicated thresholds. Direct centers tolerate drift
without a reference acquisition. Four displaced pairs at 28/64 require a
pilot per block. Allow both arms a known 128 reference beyond the last center
at +21/64, with identical noise and drift. This extends the instrument range.
Measure three stable displacements −1, 0, +1 in 64ths and recalibrate
every 1 or 64 answers. Removing four of eight measurements could save up
to half the sampling work if the remaining work were free.

Six fresh boots seeded 901 through 906, alternating order. Each timed sweep
covers both endpoint errors ±¼ and seeded interior errors across all 256
states per drift, permuted by seed. Repeat whole sweeps 32 times per arm.
Time guest source access through output store including sensor response,
placement correction, reference, quantization and decoding. No artificial
sensor delay. Count ROM for fixed constants, working storage and calibration.
Time already-visible source copy and uniform converters separately as controls.
Setup of test inputs, checking every output outside each timed sweep, guard
initialization and boot are harness costs shared across arms. Preserve raw
measurements and report boot wall time. No borrowed tape required.

Use the median of six paired tick ratios and maximum absolute deviation.
Stop after this comparison. Require at least 5% savings after uncertainty in
each family (10 and 11) and block size. Count wrong answers with correction
disabled. Repeat with complemented guard contents and require identical
answers and untouched tape. Require exact endpoint coverage including pilot
and independently check all intervals. No extrapolation to physical sensors,
unpriced precision, arbitrary drift or catalytic speedups.
