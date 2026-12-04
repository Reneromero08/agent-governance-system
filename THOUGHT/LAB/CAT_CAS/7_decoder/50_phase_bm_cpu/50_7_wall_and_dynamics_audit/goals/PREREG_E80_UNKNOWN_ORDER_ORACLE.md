# PREREG E80 - the unknown-order phase oracle from the controlled-U

**Status:** declared before the E80 run.

**Claim ceiling:** the E39 controlled-U as the unknown-order oracle at small N, the order
and factor on the tape, and the 2048-bit state audit. The tape is the substrate.

## The object

```text
oracle     the E39 qpe_distribution(n, a, T, w): the controlled-U^(2^j), the inverse
           QFT. The signature has no r and no c.
small N    N=15, 21; T=6; the x; recover_order; the order; the factor.
tape       the E23 integer tape; the x bits; the bit-exact SHA-256.
2048 bits  the unknown-order state 2^2048 amplitudes; the tape's cells.
```

## Tests

```text
T1  the circuit signature has no r and no c.
T2  the small-N oracle recovers the order and the factor.
T3  the tape restores bit-exactly.
T4  the 2048-bit state 2^2048 exceeds the tape's cells; the general RSA's oracle is
    not classically tape-resident at that scale.
```

## Predictions

```text
P1  the small-N unknown-order oracle works: the order and factor follow, no r/c passed.
P2  the tape is bit-exact at the small N.
P3  the 2048-bit state is 2^2048 amplitudes; the tape's cells are orders of magnitude
    smaller. The general RSA's unknown-order oracle requires the quantum state, not the
    classical tape. The small-N coupling is real; the 2048-bit scale is the block.
```

## Falsifier

A small-N order/factor miss, a non-bit-exact tape, or a 2048-bit state that fits the
tape's cells.
