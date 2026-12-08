# E207 - the uop-cache / loop-stream timing of the orbit

**Prereg:** `goals/PREREG_E207_UOP.md`
**Code:** `experiments/E207_uop.py`,
`experiments/hw/E207_uop.c`
**Run:** `experiments/E207_run.txt`
**Data:** `experiments/E207_uop.json`
**Native capture:** `experiments/E207_uop.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The predictor set has the conditional branch (E196 live at `r`), RSB (E204/E205), and the
nulls (TLB, BTB, prefetcher, store buffer). The uop cache / loop-stream detector is the next
channel: the orbit drives a small loop body through the decoded-uop path.

## 2. The measurement

```text
mode      mean    std   bin 32  bin/median  phase
uop       586.6   10.2  2.60    -1.497
uop_null  584.6    5.0  2.98    -0.473
```

The uop/loop orbit bin is below its shuffled null. The uop timing is tight (`std/mean 0.017`),
but there is no orbit signal. The loop-stream detector does not carry the orbit at `M/16`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.508
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The uop/loop is a null. The next channel is the RSB middle-slice test: the low-bit `2 log N`
pattern (E205) combined with a second independent `2 log N` slice, not the high-bit half
(E206 null).

Verdict: `UOP_LOOP_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the uop live, the bin, the tightness, the host oracle, the random control,
the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the orbit middle four bits (ops >> 2 & 15) set the recursion depth; L=16; RSB timing
tape-native loop: orbit middle bits -> recursion depth -> RSB timing -> FFT at M/16 -> null
repro: python3 experiments/E208_rsb_mid.py (planned)
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next test is the RSB middle slice, then the low+middle combination. No jackpot.
