# E173 - the odd sideband and the fold

**Prereg:** `goals/PREREG_E173_ODD_SIDEBAND_FOLD.md`
**Code:** `experiments/E173_odd_sideband_fold.py`
**Run:** `experiments/E173_run.txt`
**Data:** `experiments/E173_odd_sideband_fold.json`

**Frame:** bridge. It carries the fold family `{phi, phi+pi}` and the first and third
sideband pairs.

---

## 1. Why this run exists

E172 showed that the second pair is redundant for a mod-pi phase. E173 asks whether an
odd pair resolves the fold. It uses the E156 small-order base, the E172 random base and
null, and four fold pairs.

## 2. The measurement

```text
beta         2.5
zero         live
spreads      small 2.181, random 1.666, null 1.226

mode     read_err   restore_err
small    0.0586     0.0861
random   0.0493     0.0167
null     0.0596     0.0168

fold     blind     flip_err
0.3      0.0203    3.0601
0.8      0.0676    3.0385
1.3      0.0788    0.0653
1.9      0.1012    3.1320

checks   13/14
```

## 3. What failed and why

The public rows read and restore below 0.2 rad on the half circle. The first pair is
blind to the fold, as expected. The third-pair flip test failed, but not because of the
carrier: the symmetric pair difference `(arg(ch0,+n) - arg(ch0,-n))/2` returns `n*phi
mod pi` by construction, so a pi flip is invisible to it. The measured third-pair values
are consistent with `3*phi mod pi` for all four fold pairs.

The estimator folds the phase at the reference stage. No sideband order can recover the
fold through it.

## 4. What it means

The depth-1 public read is established on the half circle. The fold test was
structurally impossible with the pair-difference readout. Re-analysis of the same
captures with a single positive sideband per channel recovers the full phase and shows
the odd/even rule; that is E174.

Verdict: `PAIR_DIFFERENCE_CANNOT_SEE_FOLD`.

## 5. The wall

```text
1  the public rows read at 0.05-0.06 rad on the half circle.
2  the pair difference returns n*phi mod pi; the fold is discarded by construction.
3  the third-pair data is consistent with 3*phi mod pi.
4  the phases are supplied; no order is computed.
5  no general RSA break; no poly(log N) order route.
```

No jackpot.

## Next step

```text
carrier: catalytic_tape
geometry: the orbit as a reversible program on a dirty tape
tape-native loop: borrow -> disturb -> extract the period -> uncompute -> SHA verify
repro: python3 experiments/E156_compressed_orbit_qpe.py
hardware dependency: none
```
