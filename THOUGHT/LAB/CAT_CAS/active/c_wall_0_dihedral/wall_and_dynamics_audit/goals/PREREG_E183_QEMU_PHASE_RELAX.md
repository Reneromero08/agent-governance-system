# PREREG E183 - the coupled phase/EBM relaxation

**Status:** the device specification was fixed before the QEMU build; this prereg is
written after the first run to record the checks. The first run is
`experiments/E183_run.txt`.

**Frame:** bridge. It carries the public ring, random-coupling null, and null-score
families.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells, a public N x N coupling matrix, the score bias, and a
deterministic entropic source in the device
**Repro:** python3 experiments/E183_qemu_phase_tape.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the extended `qemu-phase-tape` device, the dihedral score table
for N=64 (d=13), a ring coupling, a random coupling, the null-score table (d=29), and the
entropic source seed.

**Verification inputs:** the device identity, score/coupling read-back, the public ring
winner against the full scan, the random-coupling null, the null-score case, the SHA-256
tape digest, and RESTORE.

**Hypothesis:** the phase relaxation runs on the device; the public ring recovers the
target; the random-coupling null may also recover it if the score bias dominates; the
null-score case does not; the SHA-256 tape digest is unchanged.

**Predicted outcome:** ring fixed 51, random fixed 13 (both the target pair), null fixed
35 (not target); 12 checks.

## The object

```text
device     qemu-phase-tape, BAR0 0x8000
regions    scores 0x1000, phases 0x2000, J 0x4000 (N=64)
registers  ITER, KAPPA, TEMP, SEED, MODE, FIXED, STEPS, PHASE, DIGEST0..7
relax      theta_i updated by the score field, the J coupling, and the seeded source
cases      ring, random J, null-score; full-scan control
```

## Tests

```text
T1  the device identity is qemu_phase_tape.
T2  the scores and coupling read back.
T3  the ring relaxation hits the target.
T4  the ring relaxation runs 80 steps.
T5  the ring phase is a Q32 pi phase.
T6  the ring SHA-256 tape digest is unchanged.
T7  the random-coupling null also hits (the null does not kill).
T8  the random-coupling SHA-256 digests are unchanged.
T9  the null-score relaxation does not hit the target.
T10 the full-scan control hits the target.
T11 RESTORE clears the score and coupling tape.
T12 no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
