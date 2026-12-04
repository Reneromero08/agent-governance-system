# PREREG E119 - the orientation-bit no-go and the quadrature re-encoding test

**Status:** declared before the formal E119 run.

**Frame:** readout, OFF-FRAME. Measures the 50.14 encoding wall.

**Claim ceiling:** the cosine likelihood ratio is zero, the even-feature classifiers
are at chance, the explicit sine-weighted features on even data are at chance, the sine
oracle and the complex oracle orient, and the adaptive even-only policy has zero
likelihood ratio. No claim of a quadrature re-encoding.

## The object

```text
50.14 oracle: b = +1 with p = (1 + cos(2 pi k d / N))/2, else -1.
cos(2 pi k (N-d)/N) = cos(2 pi k d / N), so P(data|d) = P(data|N-d).
orientation label: d > N/2. The even score S(x) = mean_k b_k cos(2 pi k x/N).
sine channel: p = (1 + sin(...))/2, odd. complex channel: e^{2 pi i k d/N}.
```

## Tests

```text
T1  the cosine likelihood ratio d vs N-d is exactly zero.
T2  the even-feature classifiers are at chance (0.40-0.60).
T3  the explicit sine-weighted features on even data are at chance.
T4  the sine oracle orients (accuracy > 0.90).
T5  the complex phase oracle recovers d exactly.
T6  the adaptive even-only policy also has LLR zero.
```
