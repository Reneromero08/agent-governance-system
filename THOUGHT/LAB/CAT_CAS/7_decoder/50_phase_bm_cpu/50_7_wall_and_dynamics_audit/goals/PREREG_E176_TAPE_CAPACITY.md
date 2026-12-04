# PREREG E176 - the tape capacity and the direct period readout

**Status:** declared before the first E176 run. E156-E158 close the phase-source
route; E176 measures the tape-native capacity and the direct period readout.

**Frame:** bridge. It carries the small-order family, the random-base capacity bound,
and the random-phase null.

**Carrier:** catalytic_tape
**Geometry:** the orbit written to a dirty tape; two cycles are written so the direct
period readout has a repeat to find
**Repro:** python3 experiments/E176_tape_capacity.py
**Hardware dependency:** none

**Construction inputs:** the E156 small-order rows (N, a, r), the 2^20-cell tape cap,
the 2038-bit random-base order bound, and a random-phase null.

**Verification inputs:** the tape write/read/restore, the direct period readout, the
capacity fit, the null, and the no-hardware check.

**Hypothesis:** the tape holds the small-order orbit (two cycles) and the direct period
readout returns r; the random-base orbit is 2^2038 values, so the tape cannot hold it;
the random-phase null has no period. The tape restores in every case.

**Predicted outcome:** the small-order rows fit and read r=64/256/1024; the random
base exceeds the tape by at least 2000 bits; the null has no period. No hardware.

## The object

```text
tape cap        2^20 cells
small rows      r=64/256/1024; 2r values; chunks=32; cells 4096/16384/65536
random base     order divides lambda ~ 2^2038; cells 2 * 2^2038 * 32
null            2*1024 random 2048-bit values; no period
readout         first-repeat period on the tape values
```

## Tests

```text
T1  the E156 modulus is 2048 bits.
T2  each small-order orbit has r distinct values.
T3  the tape fits each two-cycle orbit.
T4  the tape read matches the orbit and restores.
T5  the direct period readout returns r for each.
T6  the random-base orbit exceeds the tape.
T7  the capacity gap is at least 2000 bits.
T8  the random-phase null has no period.
T9  the null tape restores.
T10 no jackpot, no general RSA, no poly(log N) claim.
```
