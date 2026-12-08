# E197 - the poly(log N) branch-pattern timing

**Prereg:** `goals/PREREG_E197_BRANCH_LOG.md`
**Code:** `experiments/E197_branch_log.py`,
`experiments/hw/E197_branch_log.c`
**Run:** `experiments/E197_run.txt`
**Data:** `experiments/E197_branch_log.json`
**Native capture:** `experiments/E197_branch_log.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E196 found a branch-predictor timing signal at the full orbit length `r=64`. E197 asks
whether that signal compresses to `L=8/16/32` (`log N`, `2 log N`, `4 log N`) by striding
the orbit `3^(x0 + (R/L) j)`.

## 2. The measurement

```text
L   mode      mean    std   bin  bin/median  null bin/median
8   log8       98.0   8.6    64   0.86        1.51
16  log16     129.1   6.6    32   0.72        1.37
32  log32     170.4   5.7    16   1.58        1.69
```

Every reduced-length branch bin is at or below its shuffled null. The L=8 and L=16 bins are
below their nulls; the L=32 bin is just below. The nulls are at or above the noise floor.
The E196 `r=64` signal does not survive the stride.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.566
```

The host oracle is 1.00. The random is within the 0.1 gate but high (0.566 over 512 draws);
the control is not the limiting factor for the compression conclusion, which is carried by
the native bins at the nulls.

## 4. What it means

The branch pattern does not compress to `poly(log N)`. The E196 signal is a raw-orbit effect
at `r`, not a log-length sensor. The `O(r)` wall holds.

Verdict: `BRANCH_PATTERN_NO_LOG_N_COMPRESSION`.

## 5. Checks

```text
PASS  9/9
```

The checks cover the three reduced-length bins, the null floors, the host oracle, the random
control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the branch pattern does not compress below r; the reduced-length bins are at the nulls
tape-native loop: strided orbit -> branch timing -> FFT -> null -> SHA verify
repro: python3 experiments/E197_branch_log.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next route is a new physical coupling, not another branch stride. The branch predictor
is a raw-orbit sensor at `O(r)`. No jackpot.
