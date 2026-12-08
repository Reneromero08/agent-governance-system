# E120 - the in-lab phase processors on the 50.14 quadrature

**Prereg:** `goals/PREREG_E120_INLAB_SOURCE.md`
**Code:** `experiments/E120_inlab_source.py`
**Run:** `experiments/E120_run.txt`
**Data:** `experiments/E120_inlab_source.json`

**Frame:** readout, OFF-FRAME. Measures the in-lab sources.

---

**Record note.** The Phase 6 HOLO phase-cavity report already contains the
hardened homodyne version of this test: fold 1.000, orientation FAIL_CHANCE at
n=8..14, hidden control 1.000. E120's FFT/SVD results are consistent with it and
narrower; E120 is not a new crossing.

## 1. The run

```text
n=8   N=256   FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.550
n=10  N=1024  FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.510
n=12  N=4096  FFT complex exact 1.000 orient 1.000 | FFT even fold 1.000 orient 0.540
.holo phase-cavity SVD eigenmode, complex: exact 1.000 at all three
```

Checks 4/4:

```text
PASS C1 the Exp 20.5 FFT recovers d from the complex quadrature
PASS C2 the Exp 20.5 FFT orients from the complex quadrature
PASS C3 the Exp 20.5 FFT recovers the even fold but not the orientation
PASS C4 the .holo phase-cavity eigenmode recovers d from the complex quadrature
```

The Exp 20.5 readout is the grating construction: `phases = 2 pi seq / N`,
`grating = polar(1, phases)`, `spectrum = fft(grating)`, peak index, continued fraction.
The `.holo` readout is the phase-cavity eigenbasis: SVD of the signal's Hankel matrix,
then the dominant singular vector's spectrum.

## 2. What the in-lab processors can do

Both processors recover the secret exactly from the **complex quadrature**
`e^{2 pi i k d / N}`: the FFT peak is at `d`, and the eigenmode spectrum is at `d`.
The FFT also orients at 1.000. This is the positive control: the in-lab code is a
working phase processor.

On the **even cosine** `cos(2 pi k d / N)`, the FFT recovers the fold `min(d, N-d)`
exactly (1.000) but the orientation is at chance (0.51-0.55). The `.holo` eigenmode's
fold recovery degrades with N (0.95, 0.86, 0.56). The even data is fold-symmetric; no
processor can extract the sign from it.

## 3. The source audit

This is a processor test, not a supply test. The complex quadrature used as the input is
computed from `d`; in E20's enumeration it is **S2**, the smuggle. The even cosine is
**S5**, a function of the public data. The in-lab processors do not create either
channel; they read the channel they are given.

```text
S2  e^{2 pi i k d / N} computed from d     sign present, FAIL_SMUGGLE
S5  cos(2 pi k d / N), public even data    sign absent
S3  a physical carrier correlated with d   the only legitimate cheap route, not in the repo
S6  many copies, the sieve                 sign partial, 2^O(sqrt n)
```

The Exp 20.5 grating and the `.holo` phase cavity are S2/S5 processors. They orient at
1.000 when the quadrature is already in hand and stay at chance on the even data. They
do not supply the quadrature for the 50.14 secret.

## 4. The answer

Testing the in-lab source gives exactly the split E20 predicted:

```text
with the quadrature      orient 1.000  (the processor works)
with the even data       orient 0.51-0.55  (the sign is absent)
supply                   not provided: the complex input is a function of d
```

The only legitimate cheap supply remains S3, a physical carrier correlated with `d`
without computing it, which the repo does not have; or S6, the sieve, at `2^O(sqrt n)`.
No re-encoding of the public even data and no numerical phase processor closes the gap.

## 5. The wall

```text
1  the in-lab phase processors recover/orient from the complex quadrature exactly.
2  they stay at chance on the even public data; the fold is free, the sign is absent.
3  the complex input is S2 (computed from d); the supply is still S3 or S6.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
