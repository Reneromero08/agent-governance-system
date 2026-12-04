# PREREG E188 - the 50.14 phase-winding re-encoding test

**Status:** the mode 6 winding readout and the preparation set were fixed before the
passing run. The first run failed the oracle-winding check because the `N-d` ramp wraps to
a winding of `-d` (magnitude `min(d,N-d)`), not `-(N-d)`; the check now requires `+d/-d`.
The second run passed. The sign phase's nonzero winding is a fixed public value, not a
label; it is recorded, not gated. The passing run is `experiments/E188_run.txt`.

**Frame:** bridge. It carries the oracle ramps, the public preparations, the random null,
and the full-scan control.

**Carrier:** qemu_phase
**Geometry:** N phase/pi cells; mode 6 sums the signed 32-bit phase increments and returns
the signed winding; a ramp `phi_k = 2 pi d k / N` has winding `+d`, and the `N-d` ramp
wraps to `-d`
**Repro:** python3 experiments/E188_qemu_winding.py
**Hardware dependency:** none (QEMU device)

**Construction inputs:** the qemu_phase_tape mode 6 signed-winding readout; the public
dihedral tables for N=64/128/256/512; the oracle ramps `+2 pi d k / N` and
`+2 pi (N-d) k / N`; the public even phase `arccos(s/max)`; the public sign phase `0/pi`;
the public scan ramp at the detected peak; the public algebraic ramp `2 pi * 7 * k / N`; a
random phase.

**Verification inputs:** the bit-identity of the d and N-d tables; the full scan; the
signed winding of every phase tape; the paired label accuracy of the public preparations,
the random null, and the oracle selection; the SHA-256 phase-tape digest; RESTORE.

**Hypothesis:** the winding readout resolves `+d/-d` in one shot; the oracle selection
labels both orientations; every public preparation has a fixed winding and scores 0.5 on
the paired label; the scan phase equals the oracle-d phase but is applied to both labels.

**Predicted outcome:** oracle 1.0; public scan/even/sign/algebraic/random 0.5; SHA-256
unchanged; RESTORE clears.

## The object

```text
device     qemu-phase-tape, mode 6 (signed winding), BAR0 8 MiB
regions    scores 0x1000, phases 0x3000, factor 0x8000
register   REG_WINDING 0x064 (int32)
readout    W = round(sum_i wrap(phi_{i+1} - phi_i) / 2^32)
oracle     phi_k = 2 pi d k / N -> W=+d; phi_k = 2 pi (N-d) k / N -> W=-d
label      pred = d if W >= 0 else N-d
paired     the same public phase is used for both labels, so a fixed W scores 0.5
```

## Tests

```text
T1   the device identity is qemu_phase_tape.
T2   for each N: the d and N-d tables are bit-identical.
T3   for each N: the full scan hits the public peak.
T4   for each N: the device returns the signed winding.
T5   for each N: the oracle selection labels both orientations.
T6   for each N: the oracle windings are +d and -d.
T7   for each N: the public scan phase is at paired chance.
T8   for each N: the public even phase is at paired chance.
T9   for each N: the public sign phase is at paired chance.
T10  for each N: the public algebraic phase is at paired chance.
T11  for each N: the random phase is at paired chance.
T12  for each N: the public scan phase equals the oracle-d phase.
T13  for each N: the public even phase has zero winding.
T14  for each N: the SHA-256 phase tape is unchanged.
T15  the score, phase, and factor regions do not overlap.
T16  RESTORE clears the score, phase, and digest tape.
T17  no physical board; no jackpot, no general RSA, no poly(log N) claim.
```
