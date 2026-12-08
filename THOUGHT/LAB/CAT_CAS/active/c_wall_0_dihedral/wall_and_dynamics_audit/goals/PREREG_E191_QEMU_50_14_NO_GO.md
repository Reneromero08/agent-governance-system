# PREREG E191 - the 50.14 fixed-point construction and the signed-ramp no-go

**Status:** the forward/backward scan test and the no-go proof were fixed before the passing
run. The first smoke test mapped the backward fixed index with `N-fixed` instead of
`N-1-fixed`; the simple reversal is a backward scan and the mapping is now exact. The
passing run is `experiments/E191_run.txt`.

**Frame:** bridge. It carries the forward and backward fixed points, the two signed ramps,
the random direction, and the secret oracle.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells; mode 0 forward scan on the public table and on its reversal;
the forward fixed point d and the backward fixed point N-d; the signed ramps `+d` and `-d`
**Repro:** python3 experiments/E191_qemu_50_14_no_go.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape mode 0 scan; the dihedral tables for
N=64/128/256/512; the forward and reversed tables; the cell phases; the secret oracle
(mode 7).

**Verification inputs:** the forward and backward fixed points and phases; the signed
windings of the two ramps; the paired label accuracy of each fixed direction, the random
direction, and the secret oracle; the SHA-256 scan tapes; RESTORE; the no-go proof.

**Hypothesis:** the 50.14 construction returns the unordered pair {d, N-d}; a fixed
direction is a public convention and scores 0.5 on the paired orientation; the secret
oracle scores 1.0; the construction cannot supply the signed ramp without the secret.

**Predicted outcome:** forward d/+d, backward N-d/-d; fixed/random 0.5; oracle 1.0;
SHA-256 unchanged; RESTORE clears.

## The object

```text
device     qemu-phase-tape, mode 0 scan and mode 7 secret oracle
forward    scores in natural order -> fixed d, phase +2 pi d/N, ramp W=+d
backward   scores reversed -> fixed at reversed index, original N-d,
           phase -2 pi d/N, ramp W=-d
label      a fixed direction predicts one label; on {d,N-d} it is 1/2
oracle     secret d -> +d; secret N-d -> -d; 1.0
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the d and N-d tables are bit-identical.
T3   for each N: the forward scan hits d.
T4   for each N: the backward scan hits the N-d cell.
T5   for each N: the forward fixed phase is +2 pi d / N.
T6   for each N: the backward fixed phase is -2 pi d / N.
T7   for each N: the forward ramp winds +d.
T8   for each N: the backward ramp winds -d.
T9   for each N: a fixed direction is at paired chance.
T10  for each N: the random direction is at paired chance.
T11  for each N: the secret oracle labels both orientations.
T12  for each N: the secret windings are +d/-d.
T13  for each N: the forward and backward scan tapes restore.
T14  for each N: the secret tapes restore.
T15  RESTORE clears the score, phase, and digest tape.
T16  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
