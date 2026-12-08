# PREREG E162 - the modular inverse relation state

**Status:** declared before the E162 analysis. E161 used the popcount parity. E162 uses
the public modular inverse relation `(x, a^x, a^{-x})`.

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

**Hypothesis:** the inverse relation state
`1/sqrt(2^T) sum_x e^(2*pi*i*(a^x + a^{-x} mod N)/N)|x>` concentrates for the
small-order orbit; the random-base `a=2` state matches the random-phase null. The
inverse-bit variant `[a^x > a^{-x}]` is a second public invariant. The E156 full-orbit
control passes.

**Predicted outcome:** the small inverse-sum `p_top ~5.8e-3`, the small inverse-bit
`~1.2e-2`; the random-base inverse-sum `~1.2e-5`, inverse-bit `~2.3e-5`; the E156
control `~9.8e-4`. The random-base states are not concentrated.

## The object

```text
N:          2048-bit E156 semiprime; lambda 2038 bits
small:      a with exact order r=1024
random:     a=2
E156:       the full orbit state M=2r, zero phase; positive control
inverse:    a^{-x} = (a^{-1})^x mod N, T=20
invsum:     phase = 2*pi*(a^x + a^{-x} mod N)/N
invbit:     phase = 0 if a^x <= a^{-x}, else pi
null:       the same magnitudes with uniform random phases
readout:    FFT, blind limit_denominator(2^T), top-peak probability p_top
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  the small-order base has exact order 1024.
T3  the E156 full-orbit control recovers 1024.
T4  the small inverse-sum p_top is > 100x the small random null.
T5  the small inverse-sum p_top is > 100x the random-base inverse-sum.
T6  the random-base inverse-sum p_top is < 1e-4.
T7  the random-base inverse-sum p_top is < 10x its random null.
T8  the random-base inverse-sum does not recover an order (rhat=None).
T9  the small inverse-sum peak is concentrated (>5e-3).
T10 the small inverse-bit peak is concentrated (>5e-3).
T11 the random-base inverse-bit p_top is < 1e-4 and < 10x its null.
T12 the inverse-sum phase is a different public invariant than the E85 value phase
    (circular overlap < 0.5).
T13 the random-base inverse-bit does not recover an order (rhat=None).
T14 no general RSA or poly(log N) claim.
```

## Kill controls

The random-phase null has the same magnitudes. The small-order and random-base states
share the inverse construction; only the base differs. The E156 full orbit is the
positive control. The inverse relation is public and independent of the value phase and
the popcount parity. The order check alone is confounded by multiples when `2^T` is a
multiple of `r`; the peak concentration is the discriminator.
