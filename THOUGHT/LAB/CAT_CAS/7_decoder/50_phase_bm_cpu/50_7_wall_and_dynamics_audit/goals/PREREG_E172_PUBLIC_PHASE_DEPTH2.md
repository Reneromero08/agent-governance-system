# PREREG E172 - the public arithmetic phase at depth 2

**Status:** declared before the first E172 capture. E171 was an invalid pilot: the
depth-2 branch estimator used a pi/2 offset (the two representatives differ by pi) and
the random-base row used base 2 at 8 cells on a 2048-bit modulus, so every phase was a
leading zero. E172 fixes the branch and uses a spread random base. A design check
rejects any phase row whose circular spread is below 0.5 rad.

**Frame:** bridge. It carries the small-order, random-base, and random-phase null
families and the second sideband pair.
**Carrier:** audio
**Geometry:** the public arithmetic phase vector, carried as FM sidebands
**Repro:** python3 experiments/E172_public_phase_depth2.py
**Hardware dependency:** optional

**Hypothesis:** the depth-2 sideband read recovers the public arithmetic phase
`phi_i = 2*pi*(a^i mod N)/N` modulo pi for a small-order base and a 2048-bit random
base, and the random null reads with the same fidelity.

**Predicted outcome:** zero FM tone live; read and inverse residual below 0.2 rad for
all three rows; both arithmetic phase rows are spread. No order is computed.

## The object

```text
modulus:    2048-bit semiprime, p,q = 1 mod 1024
small:      a = g^(lam/r) mod N, order r=1024 (E156 construction)
random:     a uniform 2047-bit odd base, gcd(a,N)=1
null:       uniform random phi in [0,pi)
carrier:    500 Hz, 25 Hz modulation, beta=1
pairs:      first 475/525; second 450/550
read:       first = phi mod pi; second = 2*phi mod pi; branch by first
```

## Tests

```text
T1  the zero FM tone is detected.
T2  the small-order phase row is spread (std > 0.5 rad).
T3  the random-base phase row is spread (std > 0.5 rad).
T4  the small depth-2 read error < 0.2 rad.
T5  the random-base depth-2 read error < 0.2 rad.
T6  the null depth-2 read error < 0.2 rad.
T7  the small restoration residual < 0.2 rad.
T8  the random-base restoration residual < 0.2 rad.
T9  the null restoration residual < 0.2 rad.
T10 the three read errors agree within 0.1 rad.
T11 no jackpot, no general RSA, no poly(log N) claim.
```
