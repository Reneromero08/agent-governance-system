# E202 - the hardware-prefetcher timing of the orbit

**Prereg:** `goals/PREREG_E202_PREFETCH.md`
**Code:** `experiments/E202_prefetch.py`,
`experiments/hw/E202_prefetch.c`
**Run:** `experiments/E202_run.txt`
**Data:** `experiments/E202_prefetch.json`
**Native capture:** `experiments/E202_prefetch.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The physical predictor set has the conditional branch (E196 live at `r`), the DRAM row
buffer (E196 marginal), the TLB (E198 null), and the BTB (E201 null). The hardware
prefetcher is the next predictor: the orbit as a 128-byte-stride address stream through a
64 MB array.

## 2. The measurement

```text
mode            mean     std    bin 8  bin/median  phase
prefetch        1165.5   139.4  0.82   -0.891
prefetch_null   1206.1   183.4  15.43  -0.190
```

The prefetch orbit bin is below its shuffled null. The prefetch timing is tighter
(`std 139` vs `183`), but the null has a stronger period. The prefetcher does not carry the
orbit at `M/r=8`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.498
```

The host oracle is 1.00; the random is at chance. The native prefetcher has no orbit signal.

## 4. What it means

The prefetcher is a null. The physical predictor set:

```text
conditional branch    live at r (E196)
DRAM row-buffer       marginal (E196)
TLB                   null (E198)
BTB                   null (E201)
prefetcher            null (E202)
```

No hidden-order coupling. The next channel is the store buffer / memory disambiguation /
speculative execution, not another prefetch stride.

Verdict: `PREFETCHER_TIMING_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the prefetcher live, the orbit bin, the stability, the host oracle, the
random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the prefetcher orbit bin is below the null; the prefetcher does not carry the orbit
tape-native loop: orbit -> 128-byte stream -> prefetch timing -> FFT -> null -> SHA verify
repro: python3 experiments/E202_prefetch.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next channel is the store buffer / speculative execution path. No jackpot.
