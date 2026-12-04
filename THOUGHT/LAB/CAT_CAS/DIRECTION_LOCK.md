# Direction lock: catalytic entropic pi dirty tape hardware qemu

**Status:** boundary control. Read-only outside an explicit direction-maintenance task.
**Authority:** the owner's direction, 2026-12-03. It supersedes the external-device next
steps in E175, E180, `HARDWARE_CELL_SPEC.md`, and `CELL_SPEC_SMALL_N_MODULAR.md`.

## The stack

```text
catalytic    borrow -> disturb -> extract -> uncompute -> restore
entropic     the tape is dirty; entropy is the boundary bandwidth, not noise
pi           the carrier is phase/pi; 0 <-> 0, 1 <-> pi, 2*pi = closure;
             winding is the memory of the traversal
dirty tape   the substrate is the dirty tape; SHA-256 restoration
hardware     the machine is defined in QEMU; QEMU is the hardware, not a simulator
qemu         the lab's virtual hardware stack; no external device on the critical path
```

The stack is one object, not five options. The tape is dirty and entropic. The carrier is
phase/pi. The loop is catalytic. The machine is QEMU. The result is the restored tape plus
the invariant that survived.

## The rule

The next hardware is a QEMU device or machine whose state is a dirty phase/pi tape. The
device carries the tape; the loop borrows, disturbs, extracts, uncomputes, and restores.
The guest or qtest drives it. The tape restores byte-for-byte.

Do not:

```text
make an FPGA, MCU, Phenom, EVO4, or oscillator board the next step
treat QEMU as a stand-in for a missing physical machine
substitute a clean scalar or a bit-only readout for the phase/pi tape
claim a crossing without the tape restoration and the null
```

Do:

```text
name CARRIER: qemu_tape | qemu_phase | catalytic_tape
build the QEMU device or machine first
keep the phase/pi cell and the dirty tape explicit
record SHA-256 restoration and the random-coset null
```

## Why

The tape is the substrate. Phase/pi is the native coordinate. Entropy is the boundary.
QEMU is how the lab defines the machine. The external device was the drift: it moved the
programme from the tape to a purchase order.

## The next hardware

```text
device      qemu_phase_tape: a QEMU device with N phase/pi cells and a tape region
state       the phase cells are dirty; the guest writes the public samples/descriptor
loop        write -> disturb -> extract -> uncompute -> SHA verify
control     the guest CPU scan and a random-coset null
repro       python3 experiments/E182_qemu_phase_tape.py (planned)
```

The device is an extension of E181, not a new external board. E181 already runs the tape
and the 50.14 map in a QEMU guest (10/10). `phase_qemu_v0/v1` on the audio branch is the
custom-device template.

## Record anchors

```text
E156        the tape-native small-order orbit
E176        the tape capacity wall
E177/E178   the dihedral information and compute walls
E179        the relaxation representation bound
E180        the 50.14 forward substrate wall
E181        the tape and the 50.14 map inside a QEMU guest
phase_qemu  the custom QEMU device template on the audio branch
```

The next device is `qemu_phase_tape`; the next experiment is E182. No external device is
the next step. No jackpot.
