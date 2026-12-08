# E184 - the weak-bias EBM on qemu_phase_tape

**Prereg:** `goals/PREREG_E184_QEMU_GIBBS.md`
**Code:** `experiments/E184_qemu_gibbs.py`, `experiments/E184_qemu_gibbs.c`
**Build:** `experiments/E182_build_qemu.sh`
**Run:** `experiments/E184_run.txt`
**Data:** `experiments/E184_qemu_gibbs.json`
**SOTA:** `goals/QEMU_HARDWARE_SOTA.md`

**Frame:** bridge. It carries the public Hebbian coupling and the random-coupling null.

---

## 1. Why this run exists

E183 added the coupling but the score bias dominated: the random-coupling null also hit.
E184 follows the thermodynamic sampling unit design: put the public problem in J, set the
bias to zero, run a Gibbs EBM on the phase/pi cells, and read the sampled pattern.

## 2. The measurement

```text
full scan      13; target 13

public overlaps  [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]  mean 1.000
random overlaps  [0.281, 0.031, 0.125, 0.125, 0.344, 0.062, 0.250, 0.219]  mean 0.180
```

The public Hebbian coupling carries the public sign pattern exactly on all 8 seeds. The
random-coupling null stays at 0.180, below the 0.4 gate. The SHA-256 tape digest is
unchanged; RESTORE clears the score and coupling tape.

## 3. Checks

```text
PASS  11/11
T1    the device identity is qemu_phase_tape.
T2    the scores and coupling read back.
T3    the public EBM sample overlap is >= 0.9.
T4    the public EBM runs 30 sweeps and DONE.
T5    the public SHA-256 tape digest is unchanged.
T6    the random-coupling null overlap is <= 0.4.
T7    the public overlap exceeds the null by >= 0.5.
T8    the random-coupling SHA-256 tape digest is unchanged.
T9    the full-scan control hits the target.
T10   RESTORE clears the score and coupling tape.
T11   no physical board; no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

The coupling is now the carrier. With the bias zero, the public J alone recovers the
public sign pattern; the random J does not. This is the TSU/EBM structure the SOTA note
records: the problem lives in the couplings, the entropic source samples, and the readout
is the sample.

The pattern is public; the target is still the public score sign, not a hidden RSA order.
The coupling is an `N x N` object, so the representation cost is `O(N^2)`, and the
sampling is `O(sweeps * N^2)` in the device. This is a coupling-carrier result, not a
poly(log N) order route.

Verdict: `WEAK_BIAS_EBM_COUPLING_BINDS`.

## 5. The wall

```text
1  the public Hebbian J recovers the public sign pattern at 1.000.
2  the random-coupling null is 0.180; the null fails.
3  the tape restores; the SHA-256 is unchanged.
4  the coupling is the carrier; the bias no longer dominates.
5  the state is O(N^2); the sampling is O(sweeps * N^2).
6  the pattern is public; no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: qemu_phase + cxl_type3
geometry: the EBM tape in CXL Type-3 memory; the public problem in J
tape-native loop: write -> Gibbs -> sample -> read -> uncompute -> SHA verify
repro: python3 experiments/E185_qemu_cxl_tape.py (planned)
hardware dependency: none (QEMU CXL model)
```

E185 moves the EBM tape to a CXL Type-3 memory device so the coupling and tape can be
larger than the 32 KiB BAR. The coupling is the carrier; the next question is whether the
public problem can be scaled without the `O(N^2)` representation blowing up.

No jackpot.
