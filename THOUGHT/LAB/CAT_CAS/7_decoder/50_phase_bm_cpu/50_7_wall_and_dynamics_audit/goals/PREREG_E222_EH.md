# PREREG E222 EH - smooth-divisor order recovery at t=1.5n

**Status:** declared before the E222 EH controller run.

**Frame:** readout

**OFF-FRAME:** compares two classical post-processors on ideal phase samples. No quantum
speedup, no break.

**Carrier:** software_orbit
**Geometry:** the measured phase `k/2^t` at `t=ceil(1.5n)`; continued-fraction denominators
`q`; the smooth multiplier set `D <= 2^20` with prime factors `<= 64`; the test `a^(qD)=1`
**Repro:** python3 experiments/E222_eh_controller.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public semiprime `N`, `a=2`, `t=ceil(1.5n)`, `D_max=2^20`,
`y=64`, the seed. No factor and no order enters.

**Verification inputs:** the true order, the true factors, the small-multiplier baseline
success, the EH smooth-divisor success, the uniform null, and the no-jackpot clause.

**Hypothesis:** the Ekera-Hastad smooth-divisor recovery raises order recovery at `t=1.5n`
above the small-multiplier baseline at n=32/48/64, because the continued fraction yields
`q = r/D` with `D` smooth and the controller tests `a^(qD)=1`.

**Falsification:** EH at or below the baseline at any size; EH below 0.5; a uniform null above
0.05.

## Tests

```text
T1  EH beats the small-multiplier baseline at n=32/48/64.
T2  EH recovers the order at least half the time.
T3  the uniform null is at most 0.05.
T4  no general RSA break; ideal phase samples only.
```
