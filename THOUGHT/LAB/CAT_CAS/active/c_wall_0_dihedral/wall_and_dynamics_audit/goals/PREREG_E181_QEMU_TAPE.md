# PREREG E181 - the tape and the 50.14 map inside a QEMU guest

**Status:** declared before the first E181 run. E180 ran the map on the Python tape and
closed the forward route. E181 asks whether the substrate can be engineered on the
machine: the tape in guest RAM, the map on the guest CPU, SHA-256 restoration, inside
QEMU.

**Frame:** bridge. It carries the true-map and random-slope-null families.

**Carrier:** catalytic_tape
**Geometry:** the tape in guest RAM; the public samples and the 50.14 fixed-point state
**Repro:** python3 experiments/E181_qemu_tape.py
**Hardware dependency:** none (QEMU virtual substrate; no external device)

**Construction inputs:** the static guest program `E181_tape_fixed.c`, the host kernel
from the E40 QEMU lane, a busybox initramfs, and a serial console.

**Verification inputs:** the guest SHA-256 self-test, the fixed points against the public
scan, the step counts, the tape cells, the SHA-256 restoration, and the random-slope null.

**Hypothesis:** the tape and the 50.14 map run in guest RAM; the fixed point is the true
slope; the tape restores byte-for-byte; the forward scan is O(N); the null is not the
target. QEMU is the virtual substrate, not a missing device.

**Predicted outcome:** the guest boots; the SHA-256 self-test matches; fixed points
97/211/377 at N=256/512/1024; steps 96/210/376; the null fixed point is 179 against
target 211; every case accepts and restores.

## The object

```text
guest        qemu-system-x86_64, host kernel, busybox initramfs, static C
tape         uint64_t cells in guest RAM; samples + x; uncompute; SHA-256
map          f(x)=x if verify(x) else x+1 mod N; verify = public (k,b) score
cases        true256 d=97; true512 d=211; true1024 d=377; null512 d=333 target=211
checks       boot, SHA self-test, fixed points, steps, cells, restore, null
```

## Tests

```text
T1  the guest boots and completes.
T2  the guest SHA-256 self-test matches 'abc'.
T3  the N=256 fixed point is 97 and steps 96.
T4  the N=512 fixed point is 211 and steps 210.
T5  the N=1024 fixed point is 377 and steps 376.
T6  the null fixed point is not the target.
T7  every case accepts and restores.
T8  the steps grow with N.
T9  the tape cells are m+1.
T10 no external device; no jackpot, no general RSA, no poly(log N) claim.
```
