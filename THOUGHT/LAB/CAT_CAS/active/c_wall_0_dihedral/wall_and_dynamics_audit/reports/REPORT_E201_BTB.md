# E201 - the BTB timing of the arithmetic orbit

**Prereg:** `goals/PREREG_E201_BTB.md`
**Code:** `experiments/E201_btb.py`,
`experiments/hw/E201_btb.c`
**Run:** `experiments/E201_run.txt`
**Data:** `experiments/E201_btb.json`
**Native capture:** `experiments/E201_btb.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E196 measured the conditional branch predictor. The BTB is a different predictor: the
indirect branch target. The orbit selects a target from a 256-entry table; the BTB learns
the sequence; the timing is the channel. This is outside the mapped set.

## 2. The measurement

```text
mode      mean      std       bin 8  bin/median  phase
btb       22231.6   16316.4   1.89   -1.576
btb_null   6073.1     555.1   6.92   -1.387
```

The BTB orbit bin is below its shuffled null. The BTB mode is unstable (`std/mean 0.73`),
and the null has its own timing structure. The BTB does not carry the orbit at `M/r=8`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.473
```

The host oracle is 1.00; the random is at chance. The native BTB channel has no orbit signal.

## 4. What it means

The BTB is a null. The physical set now includes the BTB; no hidden-order coupling.

Verdict: `BTB_TIMING_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the BTB live, the orbit bin, the instability, the host oracle, the random
control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: hardware_probe
geometry: the BTB orbit bin is below the null; the BTB timing is unstable
tape-native loop: orbit -> indirect target -> timing -> FFT -> null -> SHA verify
repro: python3 experiments/E201_btb.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next unmapped channel is the hardware prefetcher: the orbit's address sequence through a
streaming array, with the prefetcher state as the predictor. No jackpot.
