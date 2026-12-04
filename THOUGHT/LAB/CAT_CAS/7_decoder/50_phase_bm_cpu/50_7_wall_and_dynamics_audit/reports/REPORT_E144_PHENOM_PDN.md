# E144 - the Phenom dual-lane PDN sideband

**Prereg:** `goals/PREREG_E144_PHENOM_PDN.md`
**Code:** `experiments/E144_phenom_pdn.py`; hardware `chiral_dual_lane_fixed.c` on `catcas`
**Run:** `experiments/E144_run.txt`; data `experiments/E144_dual_lane_fixed.csv`
**Data:** `experiments/E144_phenom_pdn.json`

**Frame:** readout, OFF-FRAME. A physical wall measurement on the connected Phenom.

**Later:** E145/E146 extend the dose-response to 5x/16x (hidden 0.658/0.792); E151
adds the live phase channel; E152 is a Wine compatibility lane; E153 reran the half
hidden control natively (0.611 / null 0.679, NOT LIVE). The public stays at chance.

---

## 1. The hardware

The Phenom is connected and reachable at `catcas` (Tailscale): AMD Phenom II X6 1090T,
6 cores, 31 GB, Debian 13, kernel 6.12.86, isolcpus 2-5, Rust 1.96. The lab's dual-lane
harness was rebuilt and fixed:

```text
chiral_dual_lane_fixed.c  = fullcontrol + true-candidate 2x + orient column
senders  CPUs 4/5, receiver CPU 2, tone 200 Hz, n=8, 42 trials, seed 42
modes    no_sender, public, hidden_positive
```

The first `chiral_dual_lane_full` run (5x on both lanes) was a null on the orientation
(`AUC 0.5000`) and saturated at 0.15; the fixed harness amplifies only the true candidate
2x and records the orientation.

## 2. The measurement

```text
preflight  drive=0.146730 no_send=0.012358 ratio=11.9 live=YES
CSV means  no_sender=0.009040 public=0.148057 contrast=16.4x
public     n=42 mean=+0.000135 median=-0.000606 frac=0.429 AUC=0.465
hidden 2x  n=42 mean=+0.001232 median=+0.000926 frac=0.548 AUC=0.549
```

Checks 6/6:

```text
PASS C1 the detector is live (public mean > 5x no_sender mean)
PASS C2 the public orientation AUC is at chance (<= 0.65)
PASS C3 the 2x true-candidate hidden AUC is at chance (<= 0.65)
PASS C4 the public |true-false| mean is small (<= 0.005)
PASS C5 the hidden |true-false| mean is small (<= 0.005)
PASS C6 the counts are 42 per mode with both candidate labels
```

Verdict: `PHENOM_PDN_DUAL_LANE_NO_ORIENTATION`.

## 3. What it means

The PDN lock-in is live: the drive raises the receiver magnitude by 11.9-16.4x over
no-sender. But the candidate sign is a common-mode load. The public true-vs-false
magnitude is `+0.000135` (AUC `0.465`), and even the true-candidate 2x control is at
chance (`+0.001232`, AUC `0.549`). The sideband carries the **drive**, not the
**orientation**, at n=8 and 200 Hz.

The 5x both-lane run and the 2x true-candidate run agree: the response saturates at
~0.15 and does not separate the candidate sign. The public fold orientation is not in
this physical channel at this configuration.

Caveats: one seed, one tone, one power level; 2x may be below the differential threshold;
the P-state is not pinned; the earlier off-tone control was order-flawed. This is a null
at this configuration, not a universal closure of the PDN route.

## 4. The wall

```text
1  the Phenom PDN lock-in is live to the drive (11.9-16.4x over no-sender).
2  the public orientation AUC is 0.465; the 2x true-candidate AUC is 0.549.
3  the sideband carries the drive, not the orientation at n=8, 200 Hz.
4  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
