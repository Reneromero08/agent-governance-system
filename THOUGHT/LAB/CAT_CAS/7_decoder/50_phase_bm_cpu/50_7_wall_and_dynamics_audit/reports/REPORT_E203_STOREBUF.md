# E203 - the store-buffer / memory-disambiguation timing of the orbit

**Prereg:** `goals/PREREG_E203_STOREBUF.md`
**Code:** `experiments/E203_storebuf.py`,
`experiments/hw/E203_storebuf.c`
**Run:** `experiments/E203_run.txt`
**Data:** `experiments/E203_storebuf.json`
**Native capture:** `experiments/E203_storebuf.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The predictor set has the conditional branch (E196 live at `r`), DRAM (E196 marginal), TLB
(E198 null), BTB (E201 null), and prefetcher (E202 null). The store buffer / memory
disambiguation is the next channel: the orbit drives a volatile store-then-load chain, and
the load forwards from the store buffer.

## 2. The measurement

```text
mode            mean     std     bin 8  bin/median  phase
storebuf        1153.1   1353.7  1.06   -2.618
storebuf_null   1080.7      6.3  1.97   -0.264
```

The store-buffer orbit bin is below its shuffled null. The store-buffer timing is unstable
(`std/mean 1.17`), while the null is stable. The store buffer does not carry the orbit at
`M/r=8`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.471
```

The host oracle is 1.00; the random is at chance. The native store-buffer has no orbit
signal.

## 4. What it means

The store buffer is a null. The physical predictor set:

```text
conditional branch    live at r (E196)
DRAM row-buffer       marginal (E196)
TLB                   null (E198)
BTB                   null (E201)
prefetcher            null (E202)
store buffer          null (E203)
```

No hidden-order coupling. The next channel is the speculative-execution / return-stack /
memory-dependence path.

Verdict: `STOREBUF_TIMING_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the store-buffer live, the orbit bin, the instability, the host oracle, the
random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the store-buffer orbit bin is below the null; the timing is unstable
tape-native loop: orbit -> store/load -> disambiguation timing -> FFT -> null -> SHA verify
repro: python3 experiments/E203_storebuf.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next channel is the speculative-execution / return-stack path. No jackpot.
