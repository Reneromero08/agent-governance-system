# PREREG E77 - the alias-aware u grid and the pow-verified order

**Status:** declared before the E77 run.

**Claim ceiling:** the order phase route on the tape with the alias-aware grid and the
pow verifier. The oracle is conditional; the tape is the substrate.

## The object

```text
grid       u = 1/r in [1/N, 1/3); model cos(2 pi k u); B=256, Q=32.
k rule     entropy-greedy over 16 log-spaced k (E63's rule), not the largest k.
interval   the lowest significant component; the 99.7% within it.
local      the u window around the estimate; r = 1/u.
verifier   pow(a, r, N) == 1; the factor gcd(a^(r/2) +- 1, N).
tape       the E23 integer tape, phase floor(k 2^64 / r); bit-exact SHA-256.
cases      N=65536, a=3 (r=16384; factor 2);
           N=65535, a=2 (the 16-bit 255*257; the order and the factors).
```

## Tests

```text
T1  the tape restores bit-exactly after every query.
T2  the grid recovers r; pow(a,r,N)==1; the factor is nontrivial.
T3  the work B*q + 81*q_local is below the O(N) exact posterior.
T4  Gamma = r/(3q); the 65536 Gamma is > 1.
```

## Predictions

```text
P1  the alias-aware grid plus the pow verifier recovers r at both cases.
P2  the factor is 2 at N=65536 and {255,257} at N=65535.
P3  the work is ~5e4; the tape is bit-exact; the order route is the tape.
```

## Falsifier

A grid that does not recover r after the pow verifier, a tape that does not restore, or
a factor check that fails.
