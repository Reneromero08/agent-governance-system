# PREREG E190 - the secret phase oracle and the information-boundary closure

**Status:** mode 7, the secret register, and the closure test were fixed before the passing
run. The first smoke test exposed a missing register import in the driver; the device was
unchanged. The passing run is `experiments/E190_run.txt`.

**Frame:** bridge. It carries the secret oracle pair, the public controls, and the
information-boundary closure.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells; mode 7 prepares `phi_k = 2 pi secret k / N` internally from
the secret register, without reading the score region; mode 6 reads a written phase vector
**Repro:** python3 experiments/E190_qemu_secret_oracle.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape mode 7 secret phase oracle; the dihedral tables
for N=64/128/256/512; the secret labels d and N-d; the public scan, even, algebraic, and
random phases.

**Verification inputs:** the device-internal phase ramp; the signed winding; the oracle
selection accuracy; the public paired accuracy; the zero score region for the secret cases;
the SHA-256 secret-plus-phase digest; RESTORE; the E189 invariance proof.

**Hypothesis:** the secret oracle prepares `+d` for secret d and `-d` for secret N-d and
labels both orientations at 1.0; every public preparation is at 0.5; the secret is the
hidden order, so the line is closed at the information boundary.

**Predicted outcome:** secret `+d/-d`; oracle 1.0; public 0.5; SHA-256 unchanged; RESTORE
clears.

## The object

```text
device     qemu-phase-tape, mode 7 (secret phase oracle), BAR0 8 MiB
regions    scores 0x1000 (zero for the secret cases), phases 0x3000
register   REG_SECRET 0x068 (int32)
prepare    phi_k = 2 pi secret k / N, then the signed winding
digest     zero scores + secret + phases
oracle     secret d -> +d; secret N-d -> -d
public     the scan, even, algebraic, and random phases are at 0.5
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the d and N-d tables are bit-identical.
T3   for each N: the full scan hits the public peak.
T4   for each N: the secret-d winding is +d.
T5   for each N: the secret-(N-d) winding is -d.
T6   for each N: the device prepares both secret ramps.
T7   for each N: the secret SHA-256 tapes are unchanged.
T8   for each N: the secret cases do not read the scores.
T9   for each N: the secret oracle labels both orientations.
T10  for each N: the public scan phase equals the secret-d ramp.
T11  for each N: the public phases are at paired chance.
T12  for each N: the public windings are faithful.
T13  for each N: the public SHA-256 tapes are unchanged.
T14  the score, phase, and factor regions do not overlap.
T15  RESTORE clears the secret, score, phase, and digest tape.
T16  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
