# PREREG E173 - the odd sideband carries the fold bit

**Status:** declared before the first E173 capture. E172 showed two things: the first
sideband pair reads the public arithmetic phase at 0.02-0.04 rad, and the second pair
is fragile while adding no information about a phase already folded modulo pi, because
`2*phi mod pi` is a function of `phi mod pi`. The pair that can distinguish `phi` from
`phi+pi` is the odd one. E173 tests the first pair and the third pair on both
representatives.

**Frame:** bridge. It carries the two-element family `{phi mod pi, phi mod pi + pi}`
and asks which harmonic resolves it. It does not pick a preferred representative.
**Carrier:** audio
**Geometry:** the fold family and the first/third sideband pairs
**Repro:** python3 experiments/E173_odd_sideband_fold.py
**Hardware dependency:** optional

**Construction inputs:** 500 Hz carrier, 25 Hz modulation, beta=2.5; first pair
475/525, third pair 425/575; the E156 small-order base, a 2047-bit random base, the
E172 null, and four fold pairs.

**Verification inputs:** the depth-1 read (first pair), the third-harmonic pair phase,
the inverse residual, the zero tone, and the fold-flip statistic.

**Hypothesis:** the first pair is blind to the fold: folding its read gives the same
value for `phi` and `phi+pi`. The third pair flips by pi: its read differs by pi
between the two representatives. The third harmonic is the selecting channel.

**Predicted outcome:** the public rows read and restore below 0.2 rad on the half
circle; the first-pair fold difference is below 0.2 rad; the third-pair fold difference
is within 0.3 rad of pi. No order is computed.

## The object

```text
modulus:    2048-bit semiprime, p,q = 1 mod 1024
small:      a = g^(lam/r) mod N, order r=1024
random:     a uniform 2047-bit odd base
null:       uniform random phi in [0,pi)
carrier:    500 Hz, 25 Hz modulation, beta=2.5
part A:     first pair only, phi mod pi, one capture per direction
part B:     x in {0.3,0.8,1.3,1.9}; play x and x+pi; read pairs 1 and 3
```

## Tests

```text
T1  the zero FM tone is detected.
T2  the small-order phase row is spread (std > 0.5 rad).
T3  the random-base phase row is spread (std > 0.5 rad).
T4  the small depth-1 read error < 0.2 rad on the half circle.
T5  the random-base depth-1 read error < 0.2 rad on the half circle.
T6  the null depth-1 read error < 0.2 rad on the half circle.
T7  the small restoration residual < 0.2 rad on the half circle.
T8  the random-base restoration residual < 0.2 rad on the half circle.
T9  the null restoration residual < 0.2 rad on the half circle.
T10 the three read errors agree within 0.1 rad.
T11 the first pair is blind to the fold: |fold(r1(x+pi)-r1(x))| < 0.2 rad.
T12 the third pair flips: |wrap(r3(x+pi)-r3(x)) - pi| < 0.3 rad.
T13 the first pair fold difference and the third pair flip are consistent across all four pairs.
T14 no jackpot, no general RSA, no poly(log N) claim.
```
