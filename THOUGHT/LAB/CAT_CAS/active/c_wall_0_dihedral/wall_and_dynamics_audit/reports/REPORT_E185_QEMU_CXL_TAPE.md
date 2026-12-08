# E185 - the CXL-class computational-memory EBM tape

**Prereg:** `goals/PREREG_E185_QEMU_CXL_TAPE.md`
**Code:** `experiments/E185_qemu_cxl_tape.py`, `experiments/E185_qemu_cxl_tape.c`
**Build:** `experiments/E182_build_qemu.sh` with `DEVICE_C=E185_qemu_cxl_tape.c`
**Run:** `experiments/E185_run.txt`
**Data:** `experiments/E185_qemu_cxl_tape.json`
**SOTA:** `goals/QEMU_HARDWARE_SOTA.md`

**Frame:** bridge. It carries the public Hebbian coupling, the random-coupling null, and
the capacity arithmetic.

---

## 1. Why this run exists

E184 showed the coupling is the carrier at N=64: zero bias, public J overlap 1.000, random
J null 0.180. E185 asks whether that EBM scales in device memory, and where the `O(N^2)`
coupling representation hits its wall.

The device is the lab's CXL-class computational memory: a single BAR of 8 MiB, not the
32 KiB BAR of E182-E184. The tape is the same phase/pi EBM; the memory map is widened.

## 2. The layout fix

The first E185 run failed: every phase read returned zero and the public overlap collapsed
to the all-ones baseline. The cause was a region overlap. With `TAPE_MAX_N=2048`, the
score region (0x1000 + 2048*4 = 0x3000) overlapped the phase region at 0x2000, and the read
handler checks scores before phases, so `phases[i]` was read as `scores[1024+i]`.

The fix moves the phase region to 0x3000 and the coupling to 0x8000:

```text
scores  0x1000..0x3000   2048 int32
phases  0x3000..0x5000   2048 uint32
J       0x8000..0x408000 4 MiB int8
BAR     0x800000         8 MiB
```

After the fix, the standalone bias test moves as it should: zero bias 10/16 plus, positive
bias 14/16, negative bias 2/16, and beta=0 ignores the bias.

## 3. The measurement

```text
N      J bytes   public   random   random max   scan/target
64       4 KiB    1.000    0.160      0.344       13/13
128     16 KiB    1.000    0.066      0.125       29/29
256     64 KiB    1.000    0.043      0.094       57/57
512    256 KiB    1.000    0.038      0.062      113/113
1024     1 MiB    1.000    0.035      0.047      227/227
```

The public Hebbian coupling recovers the public sign pattern exactly at every N; the
random-coupling null falls with N as expected for a random overlap. The SHA-256 tape
digest is unchanged at every N, and RESTORE clears the score and coupling tape.

## 4. The capacity wall

```text
J bytes = N^2
N=2048   4,194,304 bytes   0x8000 + 4 MiB = 0x408000 <= 0x800000   fits
N=4096  16,777,216 bytes   exceeds the 8 MiB BAR                    does not fit
device max N = 2048
BAR-only max N = floor(sqrt(0x800000 - 0x8000)) = 2884
```

The device caps at N=2048; the BAR itself would cap near N=2884. The wall is the quadratic
representation, not the sampler: the Gibbs sweep is `O(sweeps * N^2)` and at N=1024/30
sweeps that is about 31 million coupling operations per sample.

## 5. Checks

```text
PASS  32/32
T1    the device identity is qemu_phase_tape.
T2    for each N: the public overlap is >= 0.9.
T3    for each N: the random-coupling null is <= 0.4.
T4    for each N: the public exceeds the null by >= 0.5.
T5    for each N: the SHA-256 tape digest is unchanged.
T6    for each N: the Gibbs mode runs 30 sweeps and DONE.
T7    the coupling fits the BAR at N=2048.
T8    the coupling exceeds the BAR at N=4096.
T9    the device max N is the capacity limit.
T10   the score, phase, and J regions do not overlap.
T11   RESTORE clears the score and coupling tape.
T12   no physical board; no jackpot, no general RSA, no poly(log N) claim.
```

## 6. What it means

The EBM tape scales in a larger device memory and the coupling remains the carrier from
N=64 to N=1024. The public pattern is recovered without the bias, and the random-coupling
null fails at every N.

The honest limit is the representation. The coupling is `O(N^2)` bytes: 1 MiB at N=1024,
4 MiB at N=2048, 16 MiB at N=4096. The 8 MiB BAR is the device wall. This is a
coupling-carrier scaling result, not a hidden RSA order and not a poly(log N) route. The
public score table is still public; no general RSA break.

Verdict: `CXL_EBM_COUPLING_SCALES_TO_DEVICE_CAPACITY`.

## 7. The wall

```text
1  the public Hebbian EBM recovers the public sign pattern at N=64..1024.
2  the random-coupling null fails at every N (0.160 down to 0.035).
3  the tape restores; SHA-256 unchanged; RESTORE clears.
4  the coupling is the carrier from 4 KiB to 1 MiB of coupling.
5  the coupling representation is O(N^2); the 8 MiB BAR caps the device at N=2048.
6  the pattern is public; no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: qemu_phase + cxl_type3
geometry: a sparse or factored coupling that keeps the public problem while the
          representation grows sub-quadratically
tape-native loop: write -> Gibbs -> sample -> read -> uncompute -> SHA verify
repro: python3 experiments/E186_qemu_sparse_coupling.py (planned)
hardware dependency: none (QEMU device)
```

E186 tests whether the public coupling can be carried by a sparse or factored matrix, so
the representation is sub-quadratic. If the sparse coupling still recovers the public
pattern and the random sparse null fails, the next wall is the factorization, not the BAR.

No jackpot.
