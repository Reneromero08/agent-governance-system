# E181 - the tape and the 50.14 map inside a QEMU guest

**Prereg:** `goals/PREREG_E181_QEMU_TAPE.md`
**Code:** `experiments/E181_qemu_tape.py`, `experiments/E181_tape_fixed.c`
**Run:** `experiments/E181_run.txt`
**Data:** `experiments/E181_qemu_tape.json`

**Frame:** bridge. It carries the true-map and random-slope-null families.

---

## 1. Why this run exists

E180 closed the forward route on the Python tape. E181 asks whether the substrate can be
engineered on the machine: the tape in guest RAM, the map on the guest CPU, SHA-256
restoration, inside QEMU.

## 2. What was built

```text
guest        qemu-system-x86_64, host kernel 7.0.0-44 from the E40 lane
initramfs    busybox + a static C program
program      E181_tape_fixed.c: the tape, the public verifier, the 50.14 map, SHA-256
devices      the virtual CPU and RAM; no external device is attached
```

The guest writes the public samples and the state `x` to a `uint64_t` tape, iterates
`f(x) = x` if `verify(x)` else `x+1 mod N`, reads the fixed point, uncomputes the tape,
and checks SHA-256 before/after.

## 3. The measurement

```text
SHA-256 self-test   ba7816bf...f20015ad  (matches 'abc')

case       n     m   fixed  steps  cells  accept  restore  target_hit
true256   256   384    97     96    385   True    True     True
true512   512   432   211    210    433   True    True     True
true1024 1024   480   377    376    481   True    True     True
null512   512   432   179    178    433   True    True     False
```

The null is the random slope `d=333`, target `211`; the map finds `179 = 512-333`, not
the target.

## 4. Checks

```text
PASS  10/10
T1    the guest boots and completes.
T2    the guest SHA-256 self-test matches 'abc'.
T3    the N=256 fixed point is 97 and steps 96.
T4    the N=512 fixed point is 211 and steps 210.
T5    the N=1024 fixed point is 377 and steps 376.
T6    the null fixed point is not the target.
T7    every case accepts and restores.
T8    the steps grow with N.
T9    the tape cells are m+1.
T10   no external device; no jackpot, no general RSA, no poly(log N) claim.
```

## 5. What it means

The tape and the 50.14 map run inside a QEMU guest, on the guest CPU, with the tape in
guest RAM. The fixed point is the true slope, the tape restores byte-for-byte, and the
null is not the target. The digests match the native run exactly, so the result is
substrate-independent.

This is the substrate engineered on the machine. It does not cross the forward wall:
the scan is still O(N) steps (96/210/376). But the external-device objection is gone.
QEMU is the virtual substrate; the tape is the reversible memory; the machine can run the
experiment.

Verdict: `QEMU_TAPE_SUBSTRATE_LIVE__FORWARD_O_N`.

## 6. The wall

```text
1  the tape and the map run in guest RAM.
2  the fixed point is the true slope; the null is not the target.
3  the tape restores byte-for-byte in the guest.
4  the forward scan is O(N) steps and grows with N.
5  QEMU is the virtual substrate; no external device is required.
6  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: catalytic_tape + phase_qemu_v1 (custom QEMU device)
geometry: the phase device's state and the tape in guest RAM
tape-native loop: write -> phase relax -> read -> uncompute -> SHA verify
repro: python3 experiments/E182_qemu_phase.py (planned)
hardware dependency: none (QEMU custom device)
```

The next engineering step is the custom QEMU phase device from the audio branch
(`phase_qemu_v0/v1`): a virtual device whose state relaxes, rather than the guest CPU
scanning. That is the substrate test the QEMU lane makes possible.

No jackpot.
