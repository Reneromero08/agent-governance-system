# PREREG E86 - the sampled QFT at 2048 bits, the p^2 factor, the phase oracle

**Status:** declared before the E86 run.

**Claim ceiling:** the sampled QFT (the Kitaev rungs) at 2048 bits with the given phase,
the p^2 factor via isqrt, and the phase-oracle requirement. The tape is the substrate.

## The object

```text
p^2        N=8423809=2903^2; the isqrt factor 2903.
sampled QFT  the Kitaev rungs k=2^(T-1-j) at T=2048; the phase 2^j c/r; the bit; the
           x; recover_order; the factor. No 2^T amplitude array.
phase      the eigenfrequency c/r is the given phase source; the unknown-order oracle's
           state is 2^2048.
```

## Tests

```text
T1  the 25-bit p^2 factor is isqrt.
T2  the sampled QFT recovers the 2048-bit order in T rungs, not the 2^T amplitudes;
    the factor follows.
T3  the phase source is the 2^2048 unknown-order state; the measurement wall is
    cleared, the phase wall remains.
```

## Predictions

```text
P1  the p^2 factor is 2903.
P2  the sampled QFT reads the 2048-bit order in 2048 rungs (65536 measurements),
    without materializing 2^2048.
P3  the phase is the remaining wall: the 2^2048 state; the quantum QPE.
```

## Falsifier

A p^2 factor miss, an order miss at 2048 bits, or a measurement that needs 2^T
amplitudes.
