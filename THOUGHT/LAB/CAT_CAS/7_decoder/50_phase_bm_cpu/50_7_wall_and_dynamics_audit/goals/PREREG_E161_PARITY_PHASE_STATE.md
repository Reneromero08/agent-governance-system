# PREREG E161 - the parity-phase carrier state

**Status:** declared before the E161 analysis. E160 used the E85 value phase. E161 uses a
different public invariant: the parity of the binary representation of `a^x mod N`.

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

**Hypothesis:** the parity phase
`1/sqrt(2^T) sum_x (-1)^popcount(a^x mod N) |x>` is a public carrier-state preparation
independent of the E85 value phase. For the small-order orbit it should concentrate; for
the random base `a=2`, the fixed-budget prefix should match the random-phase null. The
E156 full-orbit control passes.

**Predicted outcome:** the small-order parity state has `p_top ~6e-3`; the small-order
random-phase null and the random-base parity state are `~2e-5` (T=20) or `~4e-6`
(T=22); the random-base parity is not concentrated. The E156 control is `~1e-3`.

## The object

```text
N:          2048-bit E156 semiprime; lambda 2038 bits
small:      a with exact order r=1024
random:     a=2
E156:       the full orbit state M=2r, zero phase; positive control
E85 value:  the E160 value-phase state; the independent-invariant contrast
parity:     (-1)^popcount(a^x mod N) on the exponent register, T=20,22
null:       the same magnitudes with uniform random phases
readout:    FFT, blind limit_denominator(2^T), top-peak probability p_top
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  the small-order base has exact order 1024.
T3  the E156 full-orbit control recovers 1024.
T4  the small-order parity p_top is > 100x the small-order random null.
T5  the small-order parity p_top is > 100x the random-base parity.
T6  the random-base parity p_top is < 1e-4 (not concentrated).
T7  the random-base parity p_top is < 10x its random-phase null.
T8  the random-base parity does not recover an order (rhat=None).
T9  the small-order parity peak is concentrated (p_top > 5e-3).
T10 the parity phase is a different public invariant than the E85 value phase
    (circular overlap < 0.5).
T11 no general RSA or poly(log N) claim.
```

## Kill controls

The random-phase null has the same magnitudes. The small-order and random-base states
share the parity construction; only the base differs. The E156 full orbit is the
positive control. The parity phase is a public binary invariant, not the continuous
value phase of E85. The order check alone is confounded by multiples when `2^T` is a
multiple of `r`; the peak concentration is the discriminator.
