# PREREG E92 - the direct Gauss-sum structure probe

**Status:** declared before the formal E92 run. Scratch probes at n=10..14 fixed the
construction; this run uses a fixed seed and the checks below.

**Frame:** readout, OFF-FRAME. It measures the additive Gauss sums of the orbit; it is a
wall measurement, not a forward bridge.

**Claim ceiling:** the structure of `G(k) = sum_{y in <a>} exp(2 pi i k y / N)` at
n=10..14. No claim about factoring beyond what the measurements show.

## The object

```text
H = <a> mod N, order r.
G(k) = sum_{y in H} exp(2 pi i k y / N), k = 0..N-1.
d = phi(N)/r, the index of H in (Z/N)^*.
```

## Tests

```text
T1  Parseval: sum_k |G(k)|^2 = N r.
T2  no zero Gauss sums.
T3  multiplicative invariance: G(k y) = G(k) for y in H.
T4  the unit part has d distinct values (the Gaussian periods of order d).
T5  the period difference is sqrt(c), c in {p, q, N}, the conductor of the quadratic
    character with kernel H.
T6  the unit-only inverse DFT recovers the orbit indicator iff c = N; for c = p or c = q
    it fails, because the values require the factor.
T7  the non-unit sums carry factor information and are not in the unit set.
```

## Predictions

```text
P1  the additive Gauss sums are nonzero everywhere; no short additive recurrence.
P2  the unit part compresses to d values, quadratic periods of order d.
P3  the compression is computable from N only when the conductor is N (Jacobi case);
    for conductor p or q the factor is required.
P4  the non-unit sums need the orbit; the direct route does not bypass the factor.
```

## Falsifier

A unit-only inverse that recovers the orbit for conductor p or q, or a zero Gauss sum,
or a period difference that is not sqrt(c) for c in {p,q,N}.
