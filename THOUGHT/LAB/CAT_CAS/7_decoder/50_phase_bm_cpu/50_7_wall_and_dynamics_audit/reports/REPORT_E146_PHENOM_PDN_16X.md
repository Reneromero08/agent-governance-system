# E146 - the Phenom 16x drive: hidden control live, public tape null

**Prereg:** `goals/PREREG_E146_PHENOM_PDN_16X.md`
**Code:** `experiments/E146_phenom_pdn_16x.py`; hardware `chiral_dual_lane_fixed16.c`
**Run:** `experiments/E146_run.txt`; data `experiments/E146_dual_lane_fixed16.csv`
**Data:** `experiments/E146_phenom_pdn_16x.json`

**Frame:** readout, OFF-FRAME. A physical dose-response measurement on the Phenom.

**Later:** E148 closes the scalar family; E151/E152 show the phase channel and half
carrier live (phase p ~1e-18; half hidden 0.965); the public remains null (0.497/0.600).

---

## 1. The question

The 5x true-candidate control was marginal (AUC 0.658). Raising the true-candidate drive
above the harness's 5x clamp to 16x tests whether the detector's differential sensitivity
is the limit. If the hidden control becomes clearly live while the public stays at chance,
the wall is the tape's information-absence, not the readout.

## 2. The measurement

Same Phenom harness, n=8, 42 trials, seed 42, tone 200 Hz; the true candidate is driven
16x, the false candidate 1x; the public mode is both at 1x.

```text
preflight  drive=0.153756 no_send=0.012046 ratio=12.8 live=YES
CSV means  no_sender=0.009100 public=0.148878 contrast=16.4x
public     n=42 mean=-0.002198 median=-0.001737 frac=0.476 AUC=0.434
hidden 16x n=42 mean=+0.005188 median=+0.005756 frac=0.810 AUC=0.792
dose       2x AUC=0.549  5x AUC=0.658  16x AUC=0.792
```

Checks 6/6:

```text
PASS C1 the detector is live (public mean > 5x no_sender mean)
PASS C2 the public orientation AUC is at chance (<= 0.65)
PASS C3 the 16x hidden AUC is live (>= 0.75)
PASS C4 the 16x hidden AUC beats the 5x hidden AUC by at least 0.05
PASS C5 the hidden true-false mean is positive and true>false > 0.6
PASS C6 the counts are 42 per mode with both candidate labels
```

Verdict: `PHENOM_PDN_16X_HIDDEN_LIVE__PUBLIC_NULL`.

## 3. What it means

The detector is not the bottleneck. The 16x true-candidate drive is clearly live
(`AUC 0.792`, 81% of trials true>false), and the dose-response is monotonic:
`0.549` at 2x, `0.658` at 5x, `0.792` at 16x.

The public mode, with both candidates at 1x, is at chance (`AUC 0.434`, median
`-0.001737`). The public cosine tape carries no orientation, so the physical sideband
cannot select it. This is the physical confirmation of E119: the orientation bit is
absent from the public even data. The wall is the tape, not the detector.

## 4. The exact order check

This is a one-bit orientation readout, not an order-finder. The exact order and factor
verification belongs to the QPE route (E116, `O(N)`): the public even data recovers `r`
and `pow(a,r,N)=1` with minimality. The sideband's orientation bit is not an order, and
E146 does not claim an order recovery. The hidden control's exact label is the true `d`,
which is what the AUC measures; no `pow` is applicable to the orientation bit itself.

## 5. The wall

```text
1  the detector is live to the drive (12.8-16.4x over no-sender).
2  the 16x true-candidate control is live (AUC 0.792); 2x/5x/16x = 0.549/0.658/0.792.
3  the public orientation AUC is 0.434; the public tape carries no orientation.
4  the wall is the tape's information-absence (E119), not the readout.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
