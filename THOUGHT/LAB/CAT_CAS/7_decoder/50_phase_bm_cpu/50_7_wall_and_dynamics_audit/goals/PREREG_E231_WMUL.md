# PREREG E231 - the windowed k=5 lazy multiplier in C

**Status:** declared before the E231 run.

**Frame:** readout

**OFF-FRAME:** a word-level C implementation and a gate-count model. No break.

**Carrier:** phase_cavity
**Geometry:** the window table `w*c*32^j mod N`, the unreduced accumulator, one deferred
reduction, and the mode 9 limb functions
**Repro:** /tmp/opencode/e231_traj
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public N, c, x, the window k=5. No factor enters.

**Verification inputs:** `c*x mod N`, the in-place `y=0`, the final product from Python, the
addition count, and the CCX model.

**Hypothesis:** the C multiplier and the 3084-step trajectory match big integers at n=2048.

**Falsification:** any mismatch.

## Tests

```text
T1  one multiply matches big integers.
T2  the in-place step leaves y=0 and x=c*x.
T3  the 3084-step trajectory matches the Python product.
T4  no general RSA break; a multiplier test only.
```
