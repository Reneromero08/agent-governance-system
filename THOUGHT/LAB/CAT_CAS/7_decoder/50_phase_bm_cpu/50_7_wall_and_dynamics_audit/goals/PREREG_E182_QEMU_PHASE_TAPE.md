# PREREG E182 - the qemu_phase_tape device

**Status:** written after the first device run. The device specification was fixed before
the QEMU build; this file records the checks, not a blind prediction. The first run is
`experiments/E182_run.txt`.

**Frame:** bridge. It carries the true phase tables and the random-coset null.

**Carrier:** qemu_phase
**Geometry:** a PCI device with N phase/pi cells and N public correlation scores; the
device scans the tape and returns the fixed point and its phase
**Repro:** python3 experiments/E182_qemu_phase_tape.py
**Hardware dependency:** none (QEMU PCI device)

**Construction inputs:** the `qemu-phase-tape` PCI device in QEMU 10.2.4, the public
dihedral score tables for N=256/512/1024, the Q32 phase cells, and a random-coset null.

**Verification inputs:** the device identity, the tape read-back, the fixed point against
the Python scan, the step and phase registers, the SHA-256 digest, the null, and RESTORE.

**Hypothesis:** the device is the dirty phase/pi tape. It returns the true fixed point and
its Q32 phase, the readout does not mutate the tape (SHA-256 before/after equal), the null
returns its own fixed point, and RESTORE clears the tape.

**Predicted outcome:** identity 0x11F21234; fixed points 97/211/377 at N=256/512/1024;
steps 97/211/377; the null 179 is not target 211; every digest matches; 24 checks.

## The object

```text
device     qemu-phase-tape, PCI vendor 0x1234 device 0x11f2, BAR0 0xE1000000
tape       N int32 scores at 0x1000 + N uint32 Q32 phases at 0x2000
registers  N, THRESH, STATUS, FIXED, STEPS, PHASE, COMMAND, DIGEST0..7
commands   START (scan), RESTORE (clear tape and digest)
cases      true256 d=97; true512 d=211; true1024 d=377; null512 d=333 target=211
```

## Tests

```text
T1  the device identity is qemu_phase_tape.
T2  the score tape reads back.
T3  the device fixed point matches the Python scan.
T4  the device steps match the scan.
T5  the phase register is the Q32 pi phase.
T6  SHA-256 before/after the scan is equal.
T7  the null fixed point is not the target.
T8  RESTORE clears the tape and the digest.
T9  no external device.
T10 no jackpot, no general RSA, no poly(log N) claim.
```
