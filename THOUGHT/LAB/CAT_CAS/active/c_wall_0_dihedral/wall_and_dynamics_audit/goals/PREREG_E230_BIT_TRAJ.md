# PREREG E230 - the bit-level short-DLP trajectory

**Status:** declared before the E230 run.

**Frame:** readout

**OFF-FRAME:** a small bit-level circuit simulation and a gate-count extrapolation. No break.

**Carrier:** phase_cavity
**Geometry:** the work register `x[n]`, the `n+b` accumulator, `n` controlled constant adds per
multiply, and the verified lazy reduction; `L1=m+l` phase-1 constants and `L2=l` phase-2
constants
**Repro:** python3 experiments/E230_bit_trajectory.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public `N`, `g=3`, `g2`, `x`, `x_inv`, `n=16/32`. No factor enters.

**Verification inputs:** the final product from big integers, the CCX count, and the n=2048
extrapolation.

**Hypothesis:** the bit-level trajectory matches big integers at n=16/32.

**Falsification:** a mismatch.

## Tests

```text
T1  the bit-level trajectory matches big integers.
T2  no general RSA break; a small circuit only.
```
