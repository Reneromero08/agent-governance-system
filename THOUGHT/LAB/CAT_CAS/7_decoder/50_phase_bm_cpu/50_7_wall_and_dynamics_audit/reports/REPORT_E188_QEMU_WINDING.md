# E188 - the 50.14 phase-winding re-encoding test

**Prereg:** `goals/PREREG_E188_QEMU_WINDING.md`
**Code:** `experiments/E188_qemu_winding.py`, `experiments/E188_qemu_winding.c`
**Build:** `experiments/E182_build_qemu.sh` with `DEVICE_C=E188_qemu_winding.c`
**Run:** `experiments/E188_run.txt`
**Data:** `experiments/E188_qemu_winding.json`

**Frame:** bridge. It carries the oracle ramps, the public preparations, the random null,
and the full-scan control.

---

## 1. Why this run exists

E187 showed the orientation is absent from the public amplitude/factor data. The remaining
candidate is the phase-resolving substrate: the Fourier phase `e^{2 pi i k d / N}` is odd
under `d -> N-d`, while the probability `cos(2 pi k d / N)` is even. E188 tests whether the
device can read the signed winding of a phase ramp in one shot, and whether any public
preparation supplies the correct sign.

## 2. The measurement

```text
N      oracle W     scan W   even W   sign W   alg W   random W   oracle acc   public acc
64     +13/-13       +13       0      -14      +7      -1         1.00         0.50
128    +29/-29       +29       0      -38      +7      -5         1.00         0.50
256    +57/-57       +57       0      -67      +7      -1         1.00         0.50
512    +113/-113     +113      0     -133      +7     +12         1.00         0.50
```

The public scan phase is *bit-identical* to the oracle-`d` phase (the check passes), and
its winding is `+d`. But it is applied to both orientations, so the paired accuracy is
0.50. The oracle selection applies `+d` to the `d` instance and `-d` to the `N-d`
instance; that choice requires the hidden label and reaches 1.00.

The public even phase has zero winding. The public sign phase has a fixed nonzero winding
(`-14` at N=64, `-133` at N=512) because the `0/pi` square-wave jumps are half-turns; it is
still the same phase for both orientations, so it stays at 0.50. The algebraic phase has
the public winding `+7`. The random phase gives a random winding. Every public winding is
fixed; none carries the orientation.

## 3. The wall

```text
1  the d and N-d tables are bit-identical.
2  the full scan returns d for both orientations.
3  the winding readout recovers +d/-d in one shot.
4  the public scan can prepare the +d ramp, but not choose its sign.
5  the public even/sign/algebraic phases have fixed windings and score 0.50.
6  only the oracle selection between +d and -d scores 1.00.
```

The re-encoding candidate works only if the signed ramp is prepared from the hidden
orientation. The public data supplies the magnitude `d` (the scan) but not the sign. The
50.14 fixed point is at `d`; the phase at that cell is the cell coordinate, not the signed
Fourier ramp. So the 50.14 construction as implemented does not prepare the signed ramp.

The wall is the preparation of the sign, not the readout or the carrier. No general RSA
break and no `poly(log N)` route.

Verdict: `PHASE_WINDING_READOUT_LIVE_PREPARATION_SIGN_ABSENT`.

## 4. Checks

```text
PASS  56/56
```

The checks cover the table identity, the full scan, the signed winding of every phase, the
oracle selection, the oracle `+d/-d` signs, the public scan/even/sign/algebraic/random
paired chance, the scan-equals-oracle-d identity, the even zero winding, the SHA-256 phase
tape, the region layout, RESTORE, and the no-jackpot clause.

## 5. What it means

The phase channel is live: a signed winding is read in one shot, and the oracle ramp labels
both orientations. The missing resource is the sign of the ramp. No public preparation
supplies it; the scan, the even phase, the sign phase, and the algebraic phase all have
fixed windings and score 0.50 on the paired label.

## Next step

```text
carrier: qemu_phase
geometry: a candidate preparation that combines the public algebraic winding a and the
          fixed-point magnitude d into a signed ramp
tape-native loop: write -> winding -> read -> uncompute -> SHA verify
repro: python3 experiments/E189_qemu_phase_prep.py (planned)
hardware dependency: none (QEMU device)
```

E189 should test whether the algebraic-to-phase map can supply the sign, not just the
magnitude. The prediction from the wall map is no: every public preparation is even, so
the sign remains absent. If E189 fails as predicted, the next step is a proof that the
public preparation is information-absent, not another device mode.

No jackpot.
