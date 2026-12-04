# PREREG E76 - the order zoom in u=1/r on the E23 tape

**Status:** declared before the E76 run.

**Claim ceiling:** the order phase route in `u = 1/r` on the tape, with the factor, the
work, and the bit-exact restoration. The oracle is conditional; the tape is the substrate.

## The object

```text
u grid     u in [1/N, 1]; model cos(2 pi k u); local r = 1/u.
tape       the E23 integer tape, phase k/r as floor(k * 2^64 / r); read/uncompute,
           bit-exact SHA-256.
cases      N=65536, a=3 (r=16384; factor 2);
           N=65535, a=2 (the 16-bit semiprime 255*257; the order and the factors).
```

## Tests

```text
T1  the u-grid tape restores bit-exactly after every query.
T2  the u-grid recovers r at both cases; pow(a, r, N) == 1.
T3  the factor gcd(a^(r/2) +- 1, N) is nontrivial.
T4  the work B*q + 81*q_local is below the O(N) exact posterior.
T5  Gamma = r/(3q); the N=65535 order is small, the N=65536 Gamma is > 1.
```

## Predictions

```text
P1  the u-grid recovers r at both cases; the tape is bit-exact.
P2  the factor is 2 at N=65536 and {255, 257} at N=65535.
P3  the work is ~5e4, below the O(N) exact posterior (2.6e5) and the O(N^2) QPE.
P4  the order phase route works in poly(log N) work, conditional on the phase oracle.
```

## Falsifier

A u-grid that does not recover r, a tape that does not restore, or a factor check that
fails.
