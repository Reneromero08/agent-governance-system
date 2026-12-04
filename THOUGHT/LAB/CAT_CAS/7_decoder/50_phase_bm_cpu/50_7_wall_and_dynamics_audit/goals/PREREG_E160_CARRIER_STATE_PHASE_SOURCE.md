# PREREG E160 - the carrier-state arithmetic phase source

**Status:** declared before the E160 analysis. E159 showed the native E151 drive phase is
sender-owned. E160 moves the phase into the carrier state: the E85 state
`1/sqrt(2^T) sum_x e^{2*pi*i*(a^x mod N)/N} |x>` for a small-order base and for the
random base `a=2`, against a random-phase null and the E156 full-orbit control.

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

**Hypothesis:** the public arithmetic phase in the carrier state gives a concentrated
QPE peak for a small-order orbit, but the random-base arithmetic state is
indistinguishable from the random-phase null. The E156 full-orbit control passes.

**Predicted outcome:** the small-order arithmetic state has a top-peak probability
`~7e-3`; the random-phase null and the random-base arithmetic state have `~1e-5`
(T=20) or `~4e-6` (T=22); the E156 full-orbit control has `~1e-3`. The small-order
arithmetic peak is more than 100x the null; the random-base arithmetic peak is within
2x of the null. This is a negative for the random-base phase source.

## The object

```text
N:          2048-bit E156 semiprime; lambda 2038 bits
small:      a with exact order r=1024
random:     a=2
E156:       the full orbit state M=2r, zero phase; the positive control
E85 arith:  1/sqrt(2^T) sum_x e^{2*pi*i*(a^x mod N)/N} |x>, T=20,22
E85 null:   the same magnitudes with uniform random phases
readout:    FFT, blind limit_denominator(2^T), top-peak probability p_top
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  the small-order base has exact order 1024.
T3  the E156 full-orbit control recovers 1024.
T4  the small-order arithmetic p_top is > 100x the small-order random null.
T5  the small-order arithmetic p_top is > 100x the random-base arithmetic.
T6  the random-base arithmetic p_top is within 2x of its random-phase null.
T7  the random-base arithmetic p_top is within 2x of the small-order random null.
T8  the random-base arithmetic does not recover an order (rhat=None).
T9  the small-order arithmetic peak is concentrated (p_top > 5e-3).
T10 the random-base arithmetic peak is not concentrated (p_top < 1e-4).
T11 no general RSA or poly(log N) claim.
```

## Kill controls

The random-phase null has the same magnitudes as the arithmetic state. The small-order
and random-base states share the E85 construction; only the base and the phase differ.
The E156 full orbit is the positive control. The order check alone is confounded by
multiples of `r` when `2^T` is a multiple of `r`; the peak concentration is the
discriminator, not `rhat` alone.
