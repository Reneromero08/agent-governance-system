# E159 - the native arithmetic phase-drive probe on the Phenom E151 channel

**Prereg:** `goals/PREREG_E159_ARITH_PHASE_DRIVE.md`
**Code:** `experiments/hw/chiral/chiral_dual_lane_arith_phase.c`; analyzer `experiments/E159_arith_phase_drive.py`
**Run:** `experiments/E159_run.txt`; data `experiments/E159_arith_phase.csv`

**Frame:** readout, OFF-FRAME. A physical phase-channel test, not a forward bridge.

---

## 1. Why this run exists

E151 showed the phase channel is live but sender-owned. E159 asks the direct native
question: if the drive phase is computed from a public arithmetic value `a^x mod N`,
does the receiver track the arithmetic, or only the sender's phase?

The run uses the E151-derived harness on the Phenom: sender core 4, receiver core 2,
200 Hz square wave, n=8, N=256. The amplitude pattern is the same in all modes; only
the phase differs.

```text
arith_small   a=15, order 16, phase = (a^x mod 256)/256
arith_large   a=3,  order 64, phase = (a^x mod 256)/256
phase_null    uniform random phase, same magnitude pattern
```

The E156 full-orbit control is the software small-order reference. The hardware probe
does not run the 2048-bit E156 instance; it tests whether the E151 channel can bind any
arithmetic phase.

## 2. The measurement

```text
preflight drive/no_sender ratio 2.2, live=YES

mode          n    R       cstd     mean_diff   mag
arith_small  42   0.9920   0.1265   -1.3727     0.0552
arith_large  42   0.9904   0.1391   -1.4327     0.0594
phase_null   42   0.9920   0.1264   -1.3949     0.0572
```

The receiver tracks the sender phase in all three modes. The circular concentration is
`R ~ 0.99`, the circular std is `~0.13 rad`, and the common channel offset is
`~-1.4 rad`. The large-order arithmetic target is indistinguishable from the random
phase null; the small-order control is indistinguishable from the large-order target.

## 3. Checks

```text
PASS  10/10
T1    the preflight is live (2.2 > 1.5)
T2    the small-order arithmetic phase tracks the drive (R=0.9920)
T3    the large-order arithmetic phase tracks the drive (R=0.9904)
T4    the phase-source null tracks the drive (R=0.9920)
T5    the three R values agree within 0.05
T6    the three circular std values agree within 0.05 rad
T7    the three mean offsets agree within 0.10 rad
T8    the large-order target is not distinguishable from the null
T9    the small-order control is not distinguishable from the large
T10   no arithmetic binding, no general RSA, no poly(log N) claim
```

## 4. What it means

The E151 channel is a phase transmitter, not an arithmetic phase source. It follows the
phase the sender sets, whether that phase is a small-order arithmetic value, a
large-order arithmetic value, or a random null. The arithmetic origin of the phase is
not visible at the receiver.

The E156 full-orbit control is the software small-order reference: the small-order
orbit is a known periodic phase and the hardware small-order mode tracks it. But the
large-order arithmetic target and the null track it equally, so the hardware phase
channel does not bind the random-base arithmetic phase.

## 5. The wall

```text
1  the E151 phase channel is live (preflight 2.2).
2  the small-order, large-order, and null modes all track with R ~ 0.99.
3  the large-order target is indistinguishable from the random phase null.
4  the channel is sender-owned; the arithmetic phase has no receiver signature.
5  the E156 full-orbit control is software; the hardware probe does not bind it.
6  no general RSA break; no poly(log N) order route.
```

No jackpot.
