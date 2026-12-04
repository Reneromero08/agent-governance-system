# E208 - the RSB middle-slice compression test

**Prereg:** `goals/PREREG_E208_RSB_MID.md`
**Code:** `experiments/E208_rsb_mid.py`,
`experiments/hw/E208_rsb_mid.c`
**Run:** `experiments/E208_run.txt`
**Data:** `experiments/E208_rsb_mid.json`
**Native capture:** `experiments/E208_rsb_mid.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E205 found the low-bit RSB pattern compresses to `2 log N`; E206 found the high-bit half is
null. E208 tests the middle four bits as the second independent `2 log N` slice.

## 2. The measurement

```text
mode            mean      std      bin 32  bin/median  phase
rsb_mid         12194.0   2969.5   1.74    -0.806
rsb_mid_null    13243.6   1751.1   1.56    +1.116
```

The middle-bit RSB bin is `1.74x` its median; the shuffled null is `1.56x`; the ratio is
`1.12`, below the 2x gate. The middle slice is a null. The low+middle combination is not
justified.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.541
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

Only the low-bit half compresses at `2 log N` (E205). The middle (E208) and high (E206) slices
are null. The full 8-bit orbit remains `O(r)`. The low+middle combination is moot.

Verdict: `RSB_MID_SLICE_NO_2LOG_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the middle-bit live, the bin below the 2x gate, the variability, the host
oracle, the random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the orbit odd bits (ops & 0x55) as the recursion depth; L=16; the RSB timing
tape-native loop: orbit odd bits -> recursion depth -> RSB timing -> FFT at M/16 -> null
repro: python3 experiments/E209_rsb_odd.py (planned)
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next test is the odd-bit slice, then the next predictor. No jackpot.
