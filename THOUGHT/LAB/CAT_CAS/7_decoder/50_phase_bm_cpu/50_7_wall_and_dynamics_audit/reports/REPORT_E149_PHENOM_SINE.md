# E149 - the Phenom 50.14 sine quadrature

**Prereg:** `goals/PREREG_E149_PHENOM_SINE_QUADRATURE.md`
**Code:** `experiments/E149_phenom_sine.py`; hardware `chiral_dual_lane_sine.c`
**Run:** `experiments/E149_run.txt`; data `experiments/E149_dual_lane_sine.csv`
**Data:** `experiments/E149_phenom_sine.json`

**Frame:** readout, OFF-FRAME. A physical 50.14 quadrature re-encoding test on the Phenom.

---

## 1. The candidate

The 50.14 character is `cos(2 pi d/N) + i sin(2 pi d/N)`. The even public data keeps the
cosine; the sine is the imaginary quadrature the even channel discards. The sine is odd
under the fold: `sin(2 pi (N-d) k/N) = -sin(2 pi d k/N)`. The harness drives the sine sign
as a 255/1 heavy-light pattern and measures the per-candidate lock-in magnitude.

## 2. The measurement

Same Phenom, n=8, 42 trials, seed 42, tone 200 Hz; `no_sender`, even `public`,
`hidden_positive` (16x true candidate), `sine_public`:

```text
preflight  drive=0.151816 no_send=0.015294 ratio=9.9 live=YES
CSV means  no_sender=0.007583 sine_public=0.147702 contrast=19.5x
public      n=42 mean=-0.001264 frac=0.619 AUC=0.519
sine_public n=42 mean=+0.001134 frac=0.548 AUC=0.561
hidden 16x  n=42 mean=+0.005765 AUC=0.768
toy order   3 mod 256: r=64  pow(3,64)=1  pow(3,32)=129  ok=True
```

Statistics (paired sign-flip permutation, 2000 draws; 95% normal CI):

```text
public      AUC 0.519  mean -0.001264  std 0.010999  p 0.4643  CI [-0.004591,+0.002062]  effect -0.115
sine_public AUC 0.561  mean +0.001134  std 0.013350  p 0.5832  CI [-0.002903,+0.005172]  effect  0.085
hidden 16x  AUC 0.768  mean +0.005765  std 0.011140  p 0.0030  CI [+0.002396,+0.009135]  effect  0.518
```

Checks 6/6:

```text
PASS C1 the detector is live (sine_public mean > 5x no_sender mean)
PASS C2 the even public AUC is at chance (<= 0.65)
PASS C3 the sine-public AUC is below the crossing threshold (<= 0.65)
PASS C4 the sine-public does not beat the even public by more than 0.05
PASS C5 the 16x hidden control is live (> 0.60)
PASS C6 the exact toy order check passes; the sine bit is not an order
```

Verdict: `PHENOM_SINE_QUADRATURE_NO_CROSSING`.

## 3. What it means

The sine quadrature is the closest value re-encoding so far: `0.561` versus the even
public `0.519`, a `+0.042` difference, and 54.8% of trials have the true candidate above
the false. But it is not statistically significant (`p=0.583`, CI includes 0), and it is
below the pre-registered `0.65` AUC and `+0.05` crossing margin. It is noise, not a
crossing. The 16x hidden control, by contrast, is significant (`p=0.003`, CI excludes 0,
effect 0.518).

The detector is live (19.5x over no-sender; the 16x hidden control is `0.768`), so the
null is not a dead channel. The sine sign is still a scalar load pattern; the PDN
magnitude readout does not resolve the quadrature phase. The exact toy order check passes
(`3^64 = 1 mod 256`, `3^32 = 129`), but the sine bit is not an order; the exact order
route remains the QPE (E116, `O(N)`).

## 4. The wall

```text
1  the detector is live (19.5x over no-sender; hidden 16x AUC 0.768).
2  the even public AUC is 0.519; the sine-public AUC is 0.561 (+0.042).
3  the sine quadrature is a hint, below the 0.65 / +0.05 crossing margin.
4  the exact toy order check passes; the sine bit is not an order.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
