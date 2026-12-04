# E182 - the qemu_phase_tape device

**Prereg:** `goals/PREREG_E182_QEMU_PHASE_TAPE.md`
**Code:** `experiments/E182_qemu_phase_tape.py`, `experiments/E182_qemu_phase_tape.c`
**Build:** `experiments/E182_build_qemu.sh`
**Run:** `experiments/E182_run.txt`
**Data:** `experiments/E182_qemu_phase_tape.json`

**Frame:** bridge. It carries the true phase tables and the random-coset null.

---

## 1. Why this run exists

E181 ran the tape and the 50.14 map on the guest CPU. E182 moves the tape into device
memory: a QEMU PCI device with N phase/pi cells and N public correlation scores. The
device scans the tape, returns the fixed point and its Q32 phase, and hashes the tape
before and after the scan. The control is the Python full scan; the null is a
random-coset table.

## 2. What was built

```text
QEMU       10.2.4 from the signed source archive, x86_64-softmmu
device     qemu-phase-tape, PCI vendor 0x1234 device 0x11f2
BAR0       0xE1000000, 16 KiB
tape       N int32 scores at 0x1000, N uint32 Q32 phases at 0x2000
commands   START (scan), RESTORE (clear tape and digest)
build      experiments/E182_build_qemu.sh
```

The device is the lab's virtual hardware stack: the dirty phase/pi tape lives in device
memory, not in a guest buffer.

## 3. The measurement

```text
case       n     fixed  steps  phase        digest  status
true256   256      97     97   1627389952   True    1
true512   512     211    211   1769996288   True    1
true1024 1024     377    377   1581252608   True    1
null512   512     179    179   1501560832   True    1
```

The phase register is the Q32 phase `x/N * 2^32` of the fixed point. The device steps are
the accepting index; E181's guest steps counted increments, so they are one less
(96/210/376). The null is the random slope `d=333`, target `211`; the device returns
`179 = 512-333`, not the target.

## 4. Checks

```text
PASS  24/24
T1    the device identity is qemu_phase_tape.
T2    the score tape reads back.
T3    the device fixed point matches the Python scan.
T4    the device steps match the scan.
T5    the phase register is the Q32 pi phase.
T6    SHA-256 before/after the scan is equal.
T7    the null fixed point is not the target.
T8    RESTORE clears the tape and the digest.
T9    no external device.
T10   no jackpot, no general RSA, no poly(log N) claim.
```

## 5. What it means

The phase/pi dirty tape runs in QEMU device memory. The scan is non-destructive: the
SHA-256 before and after START is identical, and RESTORE clears the tape and the digest.
The null returns its own fixed point. This is the first hardware stack the lab defines
rather than borrows.

The wall is still the O(N) scan: the device steps are 97/211/377 and grow with N. The
device does not cross the wall; it moves the tape to virtual hardware where the substrate
experiments can be defined.

Verdict: `QEMU_PHASE_TAPE_DEVICE_LIVE__FORWARD_O_N`.

## 6. SOTA-informed next device

The next device should add the hardware features the tape line needs, modeled in QEMU:

```text
phase/pi coupling     a public coupling matrix between phase cells (phase oscillator /
                      Ising relaxation) instead of only a score scan
entropic source       a deterministic stochastic/noise source in the device, so the
                      relaxation samples the entropic boundary
memory-mapped tape    a CXL/PCIe BAR or DMA region so the tape can be larger than the
                      register window
restoration           the SHA-256 non-destructive scan and a RESTORE command
```

These are QEMU device features, not external purchases. The next experiment compares the
coupled relaxation to the full scan and the random-coupling null.

## Next step

```text
carrier: qemu_phase
geometry: the phase/pi tape, a public coupling matrix, and the entropic source
tape-native loop: write -> couple -> relax -> read -> uncompute -> SHA verify
repro: python3 experiments/E183_qemu_phase_relax.py (planned)
hardware dependency: none (QEMU device)
```

The next device is E183: add the coupling matrix and the entropic source to
`qemu_phase_tape`, and run the relaxation against the scan control and the random-coupling
null. Not an external board.

No jackpot.
