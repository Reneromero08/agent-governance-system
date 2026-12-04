# PREREG E185 - the CXL-class computational-memory EBM tape

**Status:** the device layout and the scaling cases were fixed before the passing run;
this prereg records them after the layout fix. The first run failed on a region aliasing
bug, which is recorded in the report. The passing run is `experiments/E185_run.txt`.

**Frame:** bridge. It carries the public Hebbian coupling, the random-coupling null, and
the capacity arithmetic.

**Carrier:** qemu_phase (CXL-class computational memory)
**Geometry:** N binary phase/pi cells in an 8 MiB BAR; the public Hebbian coupling J at
0x8000; zero bias; the seeded entropic source; the readout is the sampled sign pattern
**Repro:** python3 experiments/E185_qemu_cxl_tape.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the `qemu-phase-tape` Gibbs mode with `TAPE_MAX_N=2048` and an
8 MiB BAR; dihedral score tables for N=64/128/256/512/1024; the Hebbian sign coupling; a
random symmetric +-1 coupling; zero bias; 8 seeds for N<=256 and 4 seeds above.

**Verification inputs:** the device identity, score/coupling read-back, the public sample
overlap, the random-coupling null, the SHA-256 tape digest, RESTORE, and the O(N^2)
capacity arithmetic.

**Hypothesis:** the public Hebbian EBM recovers the public sign pattern at every N that
fits the device; the random-coupling null fails; the tape restores; the coupling
representation is O(N^2) and hits the BAR capacity wall.

**Predicted outcome:** public overlap 1.000; random null <= 0.4; SHA-256 unchanged;
RESTORE clears; N=2048 fits and N=4096 does not.

## The object

```text
device     qemu-phase-tape, mode 2 (Gibbs EBM), BAR0 8 MiB
regions    scores 0x1000 (8 KiB max), phases 0x3000 (8 KiB max), J 0x8000 (4 MiB max)
registers  ITER=30 sweeps, KAPPA=beta, TEMP=0 (zero bias), SEED, MODE=2
public J   outer(sign(scores), sign(scores)), diagonal 0
null J     random symmetric +-1, diagonal 0
readout    x_i = sign(cos(2 pi phase_i / 2^32)); overlap |mean(x * sign(scores))|
capacity   J bytes = N^2; 2048^2 = 4 MiB fits 0x8000 + 4 MiB <= 8 MiB; 4096^2 = 16 MiB does not
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the public overlap is >= 0.9.
T3   for each N: the random-coupling null is <= 0.4.
T4   for each N: the public exceeds the null by >= 0.5.
T5   for each N: the SHA-256 tape digest is unchanged.
T6   for each N: the Gibbs mode runs 30 sweeps and DONE.
T7   the coupling fits the BAR at N=2048.
T8   the coupling exceeds the BAR at N=4096.
T9   the device max N is the capacity limit.
T10  the score, phase, and J regions do not overlap.
T11  RESTORE clears the score and coupling tape.
T12  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
