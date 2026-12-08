# PREREG E224 - the two-phase Griffiths-Niu quantum loop

**Status:** declared before the E224 run.

**Frame:** readout

**OFF-FRAME:** a small statevector simulation. No break claim.

**Carrier:** software_orbit
**Geometry:** the work register `|y>` in `C^N` initialized to `|1>`; one recycled control
qubit; phase 1 applies `g2^(2^j)` for `j=T1-1..0` with `T1=m+l`; phase 2 resets the phase
history and applies `x^(-2^j)` for `j=T2-1..0` with `T2=l`; the GN feedback
`omega_s = -pi * sum_{u<s} bit[u] 2^(u-s)`; the measured `(j,k)` enters the exact 2x2 corner
CVP
**Repro:** python3 experiments/E224_eh_quantum_loop.py
**Hardware dependency:** none (host CPU, numpy complex128)

**Construction inputs:** the public semiprime `N`, a random `g`, `g2=g^2 mod N`,
`x=g2^((N-1)/2) mod N`, `m=n/2`, `l=m+6`, the seed. No factor enters the loop.

**Verification inputs:** the true `d=(p+q-2)/2`, the measured `(j,k)`, the CVP result, the
factor check, and the uniform null.

**Hypothesis:** the sequential GN simulation recovers `d` and factors `N` at n=16 and n=20 in
at least half of 20 shots, with a null at most 0.05.

**Falsification:** recovery below 0.5, a factor failure, or a null above 0.05.

## Tests

```text
T1  the loop recovers the short log at n=16/20.
T2  the recovered d factors N.
T3  the uniform null is at most 0.05.
T4  no general RSA break; small-n statevector only.
```
