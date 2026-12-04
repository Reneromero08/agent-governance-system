# PREREG E113 - the per-bit p0 target vs the semiclassical variants

**Status:** declared before the formal E113 run.

**Frame:** readout, OFF-FRAME. Compares the exact QPE marginals with the circuit p0.

**Claim ceiling:** the per-bit marginal target and the best variant mismatch at N=21,33.

## The object

```text
exact marginals P(bit k=1) from the full QPE state (E112).
the semiclassical variant's p0 at each step; the mismatch sum (p0-marginal)^2.
the distribution TV of the best variant.
```

## Tests

```text
T1  the exact middle marginals are non-dyadic.
T2  the best circuit p0 mismatch is above 0.05.
T3  the best distribution TV is above 0.05.
T4  the sampler is not validated.
```
