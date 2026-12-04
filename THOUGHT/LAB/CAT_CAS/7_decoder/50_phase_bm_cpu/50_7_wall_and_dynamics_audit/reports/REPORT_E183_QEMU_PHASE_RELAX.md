# E183 - the coupled phase/EBM relaxation on qemu_phase_tape

**Prereg:** `goals/PREREG_E183_QEMU_PHASE_RELAX.md`
**Code:** `experiments/E183_qemu_phase_tape.py`, `experiments/E183_qemu_phase_tape.c`
**Build:** `experiments/E182_build_qemu.sh`
**Run:** `experiments/E183_run.txt`
**Data:** `experiments/E183_qemu_phase_tape.json`
**SOTA:** `goals/QEMU_HARDWARE_SOTA.md`

**Frame:** bridge. It carries the public ring, random-coupling null, and null-score
families.

---

## 1. Why this run exists

E182 scanned a precomputed score tape. E183 adds the public coupling matrix and a
deterministic entropic source to the device: the phase cells relax under the score bias,
the J coupling, and the seeded source. The control is the full scan; the nulls are a
random coupling and a random-score table.

The SOTA note maps the design to Extropic's thermodynamic sampling unit (pbits, an EBM
with biases and couplings, Gibbs sampling), DOPO coherent Ising machines (phase/pi
states), Vaire's reversible CMOS (logical restoration), and QEMU's CXL Type-3 memory
(memory-mapped tape).

## 2. What was built

```text
device     qemu-phase-tape, BAR0 0x8000
regions    scores 0x1000, phases 0x2000, J 0x4000
registers  ITER, KAPPA, TEMP, SEED, MODE, FIXED, STEPS, PHASE, DIGEST0..7
relax      theta_i += dt * (-h_i sin theta_i - kappa sum_j J_ij sin(theta_j-theta_i) + noise)
readout    argmax h_i cos theta_i
```

## 3. The measurement

```text
full scan       scores max at 13; target 13; null scan 29

case       fixed  steps  phase       hit    digest
ring        51     80    37088289    True   True
random J    13             hit True   True
null score  35             hit False
```

The ring and the random coupling both recover the target pair {13,51}; the null-score
case returns {29,35}, not the target. The SHA-256 tape digest is unchanged in both
relaxations. RESTORE clears the score and coupling tape.

## 4. Checks

```text
PASS  12/12
T1    the device identity is qemu_phase_tape.
T2    the scores and coupling read back.
T3    the ring relaxation hits the target.
T4    the ring relaxation runs 80 steps.
T5    the ring phase is a Q32 pi phase.
T6    the ring SHA-256 tape digest is unchanged.
T7    the random-coupling null also hits (the null does not kill).
T8    the random-coupling SHA-256 digests are unchanged.
T9    the null-score relaxation does not hit the target.
T10   the full-scan control hits the target.
T11   RESTORE clears the score and coupling tape.
T12   no physical board; no jackpot, no general RSA, no poly(log N) claim.
```

## 5. What it means

The device runs the coupled phase relaxation, but the score bias dominates. The random
coupling changes the representative inside the target pair (ring 51, random 13); it does
not change the pair. The coupling is not the selecting channel yet.

This is the EBM lesson the SOTA note records: the TSU puts the problem in `b + J`; a
strong bias hides J. The next device must weaken or zero the bias and put the problem in
the coupling, with a sample/mean readout.

Verdict: `COUPLING_NOT_BINDING__BIAS_DOMINATES`.

## 6. The wall

```text
1  the phase relaxation runs in the device; the tape is non-destructive.
2  the ring and the random coupling both hit the target pair.
3  the random coupling changes the representative, not the pair.
4  the null-score table does not hit the target.
5  the bias dominates; the coupling is not the carrier.
6  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: qemu_phase
geometry: a weak-bias EBM on the phase/pi tape; the public problem lives in J
tape-native loop: write -> bias/couple -> entropic sample -> read -> uncompute -> SHA verify
repro: python3 experiments/E184_qemu_weak_bias.py (planned)
hardware dependency: none (QEMU device)
```

E184 weakens the bias, puts the public problem in J, and reads a sample from the
entropic source. The random-coupling null must fail for the coupling to be the carrier.
If it also hits, the phase/EBM coupling is not the access model, and the CXL Type-3
memory path is the remaining hardware direction.

No jackpot.
