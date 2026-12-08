# PREREG E120 - the in-lab phase processors on the 50.14 quadrature

**Status:** declared before the formal E120 run.

**Frame:** readout, OFF-FRAME. Measures the in-lab sources.

**Claim ceiling:** the Exp 20.5 FFT and the .holo SVD/ESPRIT recover d from the complex
quadrature (S2, a function of d), the FFT recovers the even fold but not the orientation,
and the .holo SVD/ESPRIT is a processor, not a carrier. No claim of a quadrature supply.

## The object

```text
complex quadrature: s_k = exp(2 pi i k d / N)  (S2, computed from d)
even cosine:        c_k = cos(2 pi k d / N)     (S5, public even)
Exp 20.5 grating:   polar(1, phase) -> fft -> argmax -> frequency
.holo cavity:       SVD of the Hankel matrix -> ESPRIT ratio -> frequency
orientation:        the estimate's half (dc < N/2) vs the true half
```

## Tests

```text
T1  the Exp 20.5 FFT recovers d from the complex quadrature.
T2  the Exp 20.5 FFT orients from the complex quadrature.
T3  the Exp 20.5 FFT recovers the even fold but not the orientation.
T4  the .holo SVD/ESPRIT recovers d from the complex quadrature.
```
