# E122 - the b=2 sieve amplitude test and the label-count anomaly

**Prereg:** `goals/PREREG_E122_AMPLITUDE_TEST.md`
**Code:** `experiments/E122_amplitude_test.py`
**Run:** `experiments/E122_run.txt`
**Data:** `experiments/E122_amplitude_test.json`

**Frame:** readout, OFF-FRAME. Closes the E121 b=2 lead.

---

## 1. The run

The same first-label combination rule as the 50.2d label sieve, with per-copy complex
coefficients, normalized after each measurement, and the target label `2^(n-1)`:

```text
n=12 b=2 M=128 amp_p=1.27e-13 label_prod=1.000 label_count=106 label/amp=7.9e12
n=14 b=2 M=128 amp_p=5.64e-16 label_prod=1.000 label_count=102 label/amp=1.8e15
n=16 b=2 M=128 amp_p=2.60e-18 label_prod=1.000 label_count=98  label/amp=3.8e17
n=18 b=2 M=128 amp_p=1.26e-20 label_prod=1.000 label_count=94  label/amp=7.9e19
n=20 b=2 M=128 amp_p=6.41e-23 label_prod=1.000 label_count=90  label/amp=1.6e22
```

Standard schedule at n=16, M=128:

```text
b=2 amp_p=2.64e-18
b=4 amp_p=6.00e-09
b=7 amp_p=2.03e-07
ratio b7/b2 = 7.7e10
```

M-scaling at n=16:

```text
b=2: 2.68e-18 (M=128) -> 1.70e-20 (256) -> 1.16e-22 (512) -> 8.64e-25 (1024)
b=7: 2.28e-07 (M=128) -> 1.82e-07 (256) -> 8.00e-08 (512) -> 2.49e-08 (1024)
```

Checks 6/6:

```text
PASS C1 the b=2 amplitude is exponentially suppressed at n=16 (<1e-15)
PASS C2 more states make b=2 worse (p(1024) < p(128)/1e3)
PASS C3 the standard b=7 amplitude beats b=2 by >1e6 at n=16
PASS C4 the b=2 label production stays high while the amplitude is tiny
PASS C5 the label/amplitude ratio grows with n
PASS C6 the target readout arithmetic is exact
```

## 2. What it means

The b=2 label count is flat because the label sieve keeps copies and counts whether the
target label is present. The amplitude is the product of the combination coefficients
and the post-selection norms; it is exponentially suppressed and worsens as M grows.
The standard `b = round(sqrt(n))` schedule is not just better in labels; its amplitude
is ten orders of magnitude larger at the same M. The b=2 advantage is an artifact of
counting labels without the coefficients.

The target readout is exact when produced: the target label `2^(n-1)` carries the phase
`e^{2 pi i 2^(n-1) d / N} = (-1)^d`, so the bit is `d mod 2`. The null is chance. The
issue was never the readout; it was the probability of producing the target, which the
label count overstates.

## 3. The scope correction

The 50.2d label `M_needed` is a combinatorial proxy, not the amplitude probability. The
`2^{O(sqrt n)}` rate remains the cited Kuperberg/Regev result; the label simulation
measures the label-combination cost, not the quantum amplitude. This does not overturn
the cited rate; it narrows what the simulation verifies. The same caveat applies to the
E121 standard-b extension.

## 4. The wall

```text
1  the b=2 anomaly is closed: the amplitude is exponentially suppressed and worsens with M.
2  the standard label rate stands as a label proxy; the amplitude cost is larger.
3  no available physical S3 source (E121 audit); the chiral PDN run is unlaunched.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
