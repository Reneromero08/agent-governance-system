# E209 - the RSB odd-bit slice compression test

**Prereg:** `goals/PREREG_E209_RSB_ODD.md`
**Code:** `experiments/E209_rsb_odd.py`,
`experiments/hw/E209_rsb_odd.c`
**Run:** `experiments/E209_run.txt`
**Data:** `experiments/E209_rsb_odd.json`
**Native capture:** `experiments/E209_rsb_odd.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The RSB slice map so far: low bits positive (E205), high bits null (E206), middle bits null
(E208). The odd-bit slice `(ops >> 1) & 0x55` is the first genuinely independent partition of
the 8-bit orbit: the odd bits and the even bits `ops & 0x55` are a complete pair.

## 2. The measurement

```text
mode            mean      std        bin 32  bin/median  phase
rsb_odd         72989.5   31509.7    3.11    +2.396
rsb_odd_null    61105.3   14427.4    0.94    -0.969
```

The odd-bit RSB bin is `3.11x` its median; the shuffled null is `0.94x`; the ratio is `3.31`,
above the 2x gate. The odd-bit slice compresses at `2 log N`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.531
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The odd-bit slice is a second `2 log N` positive. The even-bit slice `ops & 0x55` is its
independent partner; if the even slice is also positive, the pair is a full 8-bit carrier.
The carrier is still supplied by the host: this measures the RSB transfer function, not a
computation of `d` from public data. The public binding remains the wall.

Verdict: `RSB_ODD_SLICE_2LOG_POSITIVE`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the odd-bit live, the bin above the 2x gate, the variability, the host
oracle, the random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the orbit even bits (ops & 0x55) as the recursion depth; L=16; the RSB timing
tape-native loop: orbit even bits -> recursion depth -> RSB timing -> FFT at M/16 -> null
repro: python3 experiments/E210_rsb_even.py (planned)
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next test is the even-bit slice, then the odd+even combined 8-bit carrier. No jackpot.
