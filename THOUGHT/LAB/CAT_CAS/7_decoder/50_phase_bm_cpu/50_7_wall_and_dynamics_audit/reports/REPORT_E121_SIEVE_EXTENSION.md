# E121 - the S6 sieve extension, the real-cosine combination, and the S3 audit

**Prereg:** `goals/PREREG_E121_SIEVE_EXTENSION.md`
**Code:** `experiments/E121_sieve_extension.py`
**Run:** `experiments/E121_run.txt`
**Data:** `experiments/E121_sieve_extension.json`

**Frame:** readout, OFF-FRAME. Measures the remaining cheap routes.

---

## 1. The standard sieve extension

The existing 50.2d Kuperberg rung measured the label sieve at n=6..30. E121 extends the
same code to n=36..62 with the standard `b = round(sqrt(n))`:

```text
  n    b   M_needed   log2M   sqrt(n)   log2M/n
  18   4    64         6.00    4.24     0.333
  24   5    128        7.00    4.90     0.292
  30   5    256        8.00    5.48     0.267
  36   6    512        9.00    6.00     0.250
  42   6    512        9.00    6.48     0.214
  48   7    1024       10.00   6.93     0.208
  54   7    1024       10.00   7.35     0.185
  60   8    2048       11.00   7.75     0.183
  62   8    2048       11.00   7.87     0.177
```

Fits: sqrt `R2=0.979` (`a=1.342`), linear `R2=0.963` (`a=0.108`), log `R2=0.983`
(`a=2.784`). The standard sieve stays subexponential, `log2M/n` falling from 0.33 to
0.18. It does not beat the barrier, and over this range the log fit is as good as the
sqrt fit, exactly the degeneracy 50.2d recorded.

## 2. The b=2 label anomaly (unverified)

The b scan is not flat, and one variant looks better than the standard schedule:

```text
n=36: b=2:128  b=3:128  b=4:128  b=5:256  b=6:512  b=7:512  b=8:1024
n=48: b=2:128  b=3:128  b=4:256  b=5:256  b=6:512  b=7:1024 b=8:1024
n=60: b=2:128  b=3:256  b=4:256  b=5:512  b=6:1024 b=7:1024 b=8:2048
```

`b=2` needs only `M=128` at n=36, 48, and 60. If that were the quantum cost, it would
beat `2^O(sqrt n)`. It is not verified. The 50.2d sieve is a **label** simulation: it
combines labels and counts the target label's appearances, but it does not track the
combination amplitudes. The amplitude of the target label is a sum over paths with the
coset phases, and it can be exponentially suppressed even when the label is present. The
b=2 anomaly is therefore a lead, not a beat. The amplitude test is E122.

## 3. The real-cosine combination

A classical fixed-mode sampler can combine real samples by products:
`c = b1*b2` at `k1+k2=target` has `E[c] = 0.5(cos(theta1+theta2) + cos(theta1-theta2))`.
The SNR vs the number of pairs P:

```text
n=8   SNR slope 0.498  orientation 0.460
n=10  SNR slope 0.419  orientation 0.493
n=12  SNR slope 0.419  orientation 0.480
n=14  SNR slope 0.396  orientation 0.547
```

The slope is ~0.5, so the sample cost is the birthday `2^{n/2}`, worse than the coset
sieve's `2^sqrt(n)`. The signed-mean orientation classifier is at chance (0.46-0.55):
the products of even data are even. The fixed-mode real-data route is both slower and
orientation-blind.

## 4. The S3 audit

```text
HOLO phase-cavity homodyne (Phase 6)   numerical   public FAIL_CHANCE, hidden 1.000
chiral phase-kickback probe            numerical   public FAIL_CHANCE, hidden 1.000
Exp 20.5 grating / .holo SVD (E120)    numerical   needs the quadrature as input
Phenom PDN (Phase 5.10)                physical    scalar/even, no quadrature
chiral PDN native run                  physical    LAUNCHED (Ryzen, E124): public NO_CROSSING, hidden 1.000
```

No available physical phase-resolving source supplies the sine. The Phase 6 HOLO
homodyne report already contains the hardened version of this test (fold 1.000,
orientation `FAIL_CHANCE` at n=8..14, hidden control 1.000); E120's FFT/SVD results are
consistent with it and narrower. The native PDN run is launched on this host (E124): public no-crossing, hidden
1.000. The Phenom-specific replication is not the missing piece; the public
orientation is absent (E119).

## 5. The wall

```text
1  the standard-b label sieve is 2^O(sqrt n) at n=36..62; no beat.
2  the b=2 label count is flat, but it is labels, not amplitudes; unverified.
3  the real-cosine combination is 2^(n/2) and orientation-blind.
4  no available physical S3 source; the chiral PDN run is unlaunched.
```

No jackpot.
