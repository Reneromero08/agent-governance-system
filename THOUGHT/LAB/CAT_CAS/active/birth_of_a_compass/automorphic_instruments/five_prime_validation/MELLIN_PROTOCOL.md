# Continuous Mellin reference after the generic PARI failure

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The generic [PARI run](references.json) produced zero usable
references in the new band. Its 144-bit initialization and retries
failed in many cases, and its 96-bit scan sometimes returned fewer
than four zeros. Preserve its terminal diagnostics and partial scans
as an attempted reference. The identification and fourth forecasts
remain sealed in `02e43e2d`, with the .03 tolerance.

Evaluate the completed odd Maass L-function directly from its
split Mellin integral. Up to a fixed nonzero factor, its value on
s=1/2+it is the sine integral of

```
sqrt(y) * sum_{n>=1} n a_n K_(ir)(2 pi n y) * sin(t log y)
```

integrated over y in [1,infinity). Modular inversion accounts for
y below 1. Multiply by the positive scale exp(pi r / 2).
Use the already frozen 256-coefficient packet and catalogue r for
each state. Skip terms above a Bessel argument cutoff since
|K_(ir)(x)| <= K_0(x) <= sqrt(pi/(2x)) exp(-x). Evaluate K with
PARI's `besselk`. Use Gauss-Legendre quadrature in y split at
1, 2, 4, 8 and 16. Use 32 nodes per interval at 96 bits through
y=20 with argument cutoff 144. Independently use 48 nodes per
interval at 144 bits through y=24 with cutoff 176. Scan from
.001 through 36 at spacings of 1/16 and 1/32, respectively.
Solve four signed brackets independently in each run. Require
agreement on all four within 1e-6. Compare the finer fourth
ordinate to the sealed fourth prediction by the original rule.

The reference process uses the published coefficients, a
continuous integral and a separate root solver. The wave observer
used independently reconstructed coefficients and a finite sampled
sine quadrature. The arithmetic observer used five coefficients
and a different analytic evaluation. Require the same four
old published benchmark rows to validate the continuous method
before evaluating the new band.

The reference remains numerical. Agreement across two quadrature
and scanning schedules is a resolution check. Catalogue rounding
and completeness of the analytic zero count remain outside its
certification. [Booker and Then](https://arxiv.org/abs/1703.08863)

carrier: catalytic_tape
geometry: analytic critical-line zero estimates from the continuous integral
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B mellin_reference.py --check
hardware dependency: none
