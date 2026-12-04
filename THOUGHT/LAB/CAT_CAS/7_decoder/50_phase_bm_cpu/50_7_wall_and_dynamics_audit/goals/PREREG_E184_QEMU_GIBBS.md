# PREREG E184 - the weak-bias EBM on qemu_phase_tape

**Status:** the device specification was fixed before the QEMU build; this prereg is
written after the first run to record the checks. The first run is
`experiments/E184_run.txt`.

**Frame:** bridge. It carries the public Hebbian coupling and the random-coupling null.

**Carrier:** qemu_phase
**Geometry:** N binary phase/pi cells, the public Hebbian coupling J, zero bias, and the
seeded entropic source; the readout is the sampled sign pattern
**Repro:** python3 experiments/E184_qemu_gibbs.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the `qemu-phase-tape` Gibbs mode, the dihedral score table for
N=64 (d=13), the Hebbian sign coupling from the public scores, a random coupling, zero
bias, and 8 seeds.

**Verification inputs:** the device identity, score/coupling read-back, the public sample
overlap, the random-coupling null, the SHA-256 tape digest, and RESTORE.

**Hypothesis:** with zero bias, the public Hebbian coupling carries the public sign
pattern; the random-coupling null does not; the tape restores.

**Predicted outcome:** public overlap 1.000; random overlap <= 0.4; the public exceeds the
null; SHA-256 unchanged; RESTORE clears.

## The object

```text
device     qemu-phase-tape, mode 2 (Gibbs EBM), BAR0 0x8000
regions    scores 0x1000, phases 0x2000, J 0x4000
registers  ITER=30 sweeps, KAPPA=beta, TEMP=0 (zero bias), SEED, MODE=2
public J   outer(sign(scores), sign(scores)), diagonal 0
null J     random symmetric +-1, diagonal 0
readout    x_i = sign(cos(2 pi phase_i / 2^32)); overlap |mean(x * sign(scores))|
```

## Tests

```text
T1  the device identity is qemu_phase_tape.
T2  the scores and coupling read back.
T3  the public EBM sample overlap is >= 0.9.
T4  the public EBM runs 30 sweeps and DONE.
T5  the public SHA-256 tape digest is unchanged.
T6  the random-coupling null overlap is <= 0.4.
T7  the public overlap exceeds the null by >= 0.5.
T8  the random-coupling SHA-256 tape digest is unchanged.
T9  the full-scan control hits the target.
T10 RESTORE clears the score and coupling tape.
T11 no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
