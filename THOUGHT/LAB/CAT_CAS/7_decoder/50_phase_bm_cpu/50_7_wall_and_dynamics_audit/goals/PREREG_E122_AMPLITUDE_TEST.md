# PREREG E122 - the b=2 sieve amplitude test and the label-count anomaly

**Status:** declared before the formal E122 run.

**Frame:** readout, OFF-FRAME. Closes the E121 b=2 lead.

**Claim ceiling:** the b=2 amplitude is exponentially suppressed and gets worse with M;
the standard b=7 amplitude is much larger; the label count is a combinatorial proxy,
not the quantum probability. No claim of a verified beat.

## The object

```text
The 50.2d first-label combination rule with per-copy coefficients:
  group labels by the low cleared+bb bits; for each group, k0 = first label;
  append (k - k0) mod N with coefficient c0*c/sqrt(2);
  normalize after each round; target = 2^(n-1); probability = |sum c_target|^2 * prod norm^2.
Compare to the label-only production (the target label present).
```

## Tests

```text
T1  the b=2 amplitude is exponentially suppressed at n=16 (<1e-15).
T2  more states make b=2 worse (p(1024) < p(128)/1e3).
T3  the standard b=7 amplitude beats b=2 by >1e6 at n=16.
T4  the b=2 label production stays high while the amplitude is tiny.
T5  the label/amplitude ratio grows with n.
T6  the target readout arithmetic is exact.
```
