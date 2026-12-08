# PREREG E138 - the half-frequency fold-odd readout

**Status:** declared before the E138 run.

**Frame:** readout, OFF-FRAME. Closes a re-encoding candidate; wall measurement.

**Hypothesis:** the half-frequency cosine `cos(pi d/N)` is odd under the fold
`d -> N-d`, unlike the even `cos(2 pi d/N)`. It might expose the orientation bit and
give a different or cheaper period signal.

**Predicted barrier:** the fold is a value symmetry, not a time shift. The half cosine
is still `r`-periodic in `x`, its autocorrelation peaks at lag `r` like the even one,
its peaks sit at multiples of `M/r` but are not an equal-magnitude comb, and the cost
is `O(r)` samples. The bit is real but not order-bearing.

**Amended in place 2026-12-02, after the E138 run.** The "DC-dominated" prediction is
withdrawn: the complex half signal has a DC ratio of 3.75-19.79, not uniformly above 4,
and the real half cosine splits into conjugate frequencies. The measured statement is
that the half cosine is `r`-periodic (peaks at multiples of `M/r`) but not a clean
equal-magnitude comb.

## Tests

```text
T1  the even cosine is invariant under the fold.
T2  the half cosine is odd under the fold.
T3  both signals are r-periodic in x.
T4  both autocorrelations peak at lag r (positive).
T5  [AMENDED] the half cosine is r-periodic (peaks at multiples of M/r) but not
    an equal-magnitude comb.
T6  the sample cost is M = 4r (O(r), not poly).
```
