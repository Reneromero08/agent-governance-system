# E145 - the Phenom 5x true-candidate drive

**Prereg:** `goals/PREREG_E145_PHENOM_PDN_5X.md`
**Code:** `experiments/E145_phenom_pdn_5x.py`; hardware `chiral_dual_lane_fixed5.c`
**Run:** `experiments/E145_run.txt`; data `experiments/E145_dual_lane_fixed5.csv`
**Data:** `experiments/E145_phenom_pdn_5x.json`

**Frame:** readout, OFF-FRAME. A physical dose-response measurement on the Phenom.

**Later:** E146 extends to 16x (hidden 0.792); E151/E152 add the phase channel and half
carrier (0.965); the public remains null.

---

## 1. The question

E144's 2x true-candidate control was at chance (AUC 0.549). Does a 5x true-candidate drive
raise the bound-orientation AUC? If yes, the detector's differential sensitivity was the
limit; the public null is then the tape's information-absence. If no, the detector's
sensitivity is the wall.

## 2. The measurement

Same Phenom harness, same n=8, 42 trials, seed 42, tone 200 Hz; only the true-candidate
amplification changes from 2x to 5x (the false candidate stays 1x).

```text
preflight  drive=0.153563 no_send=0.014136 ratio=10.9 live=YES
CSV means  no_sender=0.009308 public=0.149082 contrast=16.0x
public     n=42 mean=-0.000039 median=-0.001082 frac=0.381 AUC=0.428
hidden 5x  n=42 mean=+0.003782 median=+0.002346 frac=0.690 AUC=0.658
E144 2x hidden AUC=0.549
```

Checks 6/6:

```text
PASS C1 the detector is live (public mean > 5x no_sender mean)
PASS C2 the public orientation AUC is at chance (<= 0.65)
PASS C3 the 5x hidden AUC is above 0.60
PASS C4 the 5x hidden AUC beats the 2x hidden AUC by at least 0.05
PASS C5 the 5x hidden |true-false| mean is small (<= 0.005)
PASS C6 the counts are 42 per mode with both candidate labels
```

Verdict: `PHENOM_PDN_5X_BOUND_ORIENTATION_MARGINAL__PUBLIC_NULL`.

## 3. What it means

The dose-response is real: the true-candidate 5x drive raises the bound-orientation AUC
from `0.549` (2x) to `0.658` (5x), a gain of `0.109`; 69% of trials have the true
candidate's magnitude above the false. The detector can see a 5x bound load difference.

But the public mode, with both candidates at 1x, stays at chance (`AUC 0.428`, median
`-0.001082`). The public tape does not bind the orientation, so the public null is not
just a detector-sensitivity failure: the wall is the tape's information-absence (E119),
not only the readout.

The 5x hidden control is marginal, not a strong `1.000` control. It is one seed, one
tone, one power level, and 5x is the harness's maximum. The result is a dose-response
edge, not a crossing.

## 4. The wall

```text
1  the detector is live to the drive (10.9-16.0x over no-sender).
2  the 5x true-candidate control is marginally live (AUC 0.658 vs 2x 0.549).
3  the public orientation AUC is 0.428; the public tape does not bind the orientation.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
