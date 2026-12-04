# PREREG E102 - the tape-native order search

**Status:** declared before the formal E102 run.

**Frame:** readout, OFF-FRAME. It measures the self-seeded order search on the tape; it
is a wall measurement.

**Claim ceiling:** the tries, factor, and bit-exact restoration of a random-walk order
search for a fixed list of small N. No claim of a general order-finding algorithm.

## The object

```text
N, a. R = bitlength(N). Candidate cand is R bits, kept on the E23 tape (one cell per bit).
Each try: draw a fresh R-bit candidate, apply the XOR difference as recorded tape flips,
check a^cand = 1 mod N. A hit is a multiple of the order; gcd(a^(cand/2) +/- 1, N) may
factor N. After the result, uncompute the flips and restore the exact digest.
```

## Tests

```text
T1  the search finds a multiple of the order for every N.
T2  a nontrivial factor follows for every N.
T3  the tape restores bit-exactly.
T4  the tries scale as N (log-log slope in [0.8,1.2]).
T5  tries/r is O(1) (a coupon-style hit).
T6  the order search is O(N), not poly(log N).
```

## Predictions

```text
P1  the density of multiples of r in [1,2^R) is 1/r, so tries ~ r ~ O(N).
P2  the log-log slope is ~1; tries/r is O(1).
P3  the factor follows after a few even multiples with nontrivial gcd.
P4  the tape restores exactly.
```

## Falsifier

A poly(log N) tries profile (slope near 0), a failed restoration, or a found multiple
that does not factor after the gcd attempts.
