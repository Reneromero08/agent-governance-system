# PREREG E223 - the true Ekera-Hastad short-DLP post-processor

**Status:** declared before the E223 run.

**Frame:** readout

**OFF-FRAME:** tests a classical post-processor on synthetic peak pairs. No quantum
simulation, no break.

**Carrier:** software_orbit
**Geometry:** the short logarithm `d = (p+q-2)/2 < 2^m` with `m=n/2`; the two-phase peak pair
`(j,k)` with `j*d + 2^m*k = alpha (mod 2^(m+l))`, `|alpha| < 2^m`; the 2x2 lattice spanned by
`(j,1)` and `(2^(m+l),0)`; exact Lagrange-Gauss plus a 7x7 Babai scan
**Repro:** python3 experiments/E223_eh_short_dlp.py
**Hardware dependency:** none (host CPU, exact big integers)

**Construction inputs:** the public semiprime `N`, a random `g`, `g2=g^2 mod N`,
`x=g2^((N-1)/2) mod N`, `m=n/2`, `l=m+6`, and jitter `+-2`. No factor enters the
post-processor.

**Verification inputs:** the true factors, the true `d`, the recovered value, the factor
check, and the uniform null.

**Hypothesis:** the exact 2x2 Gauss post-processor recovers `d` from a jittered peak pair at
least 90 percent of the time at n=32/64/128, and the recovered `d` factors `N`, while a
uniform pair succeeds at most 5 percent.

**Falsification:** recovery below 0.9 at any size, a factor failure, or a null above 0.05.

## Tests

```text
T1  g2^d = x for the true short logarithm.
T2  the 2x2 Gauss post-processor recovers d at least 90 percent.
T3  the recovered d factors N at least 90 percent.
T4  the uniform null is at most 0.05.
T5  no general RSA break; a post-processor test only.
```
