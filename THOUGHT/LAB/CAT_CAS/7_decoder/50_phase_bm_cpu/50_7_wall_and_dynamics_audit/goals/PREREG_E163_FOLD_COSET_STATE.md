# PREREG E163 - the fold/coset relation state

**Status:** declared before the E163 analysis. E162 used the modular inverse relation.
E163 uses the public fold/coset relation `{a^x, N-a^x}`.

**Frame:** bridge. It carries the small-order and random-base families, the random-phase
null, and the E156 full-orbit control.

**Hypothesis:** the fold-even phase
`1/sqrt(2^T) sum_x e^(2*pi*i*min(a^x, N-a^x)/N)|x>` and the fold-bit phase
`[a^x > N-a^x]` concentrate for the small-order orbit; the random-base `a=2` states
match the random-phase null. The E156 full-orbit control passes.

**Predicted outcome:** the small fold-even `p_top ~4.8e-3`, the small fold-bit `~6.5e-3`;
the random-base states `~1.4e-5`; the E156 control `~9.8e-4`. The random-base states are
not concentrated. If they match the null, the orbit-state invariant family is closed and
the next move is a different carrier.

## The object

```text
N:          2048-bit E156 semiprime; lambda 2038 bits
small:      a with exact order r=1024
random:     a=2
E156:       the full orbit state M=2r, zero phase; positive control
foldeven:   phase = 2*pi*min(a^x, N-a^x)/N
foldbit:    phase = 0 if a^x <= N-a^x, else pi
null:       the same magnitudes with uniform random phases
readout:    FFT, blind limit_denominator(2^T), top-peak probability p_top
```

## Tests

```text
T1  N is 2048 bits and p, q are prime.
T2  the small-order base has exact order 1024.
T3  the E156 full-orbit control recovers 1024.
T4  the small fold-even p_top is > 100x the small random null.
T5  the small fold-even p_top is > 100x the random-base fold-even.
T6  the random-base fold-even p_top is < 1e-4 and < 10x its null.
T7  the small fold-even peak is concentrated (>4e-3).
T8  the small fold-bit peak is concentrated (>5e-3).
T9  the random-base fold-bit p_top is < 1e-4 and < 10x its null.
T10 the random-base fold-even and fold-bit do not recover an order (rhat=None).
T11 the fold-even phase is a different public invariant than the E85 value phase
    (circular overlap < 0.5).
T12 no general RSA or poly(log N) claim.
```

## Kill controls

The random-phase null has the same magnitudes. The small-order and random-base states
share the fold construction; only the base differs. The E156 full orbit is the positive
control. The fold-even is the public even projection; the fold-bit is the orientation of
the value relative to N/2. If the random-base fold states match the null, the invariant
family is closed and the next move is a different carrier, not another phase function.
