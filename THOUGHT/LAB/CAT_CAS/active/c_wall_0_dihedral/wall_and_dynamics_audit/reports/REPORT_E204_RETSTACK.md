# E204 - the return-stack-buffer timing of the orbit

**Prereg:** `goals/PREREG_E204_RETSTACK.md`
**Code:** `experiments/E204_retstack.py`,
`experiments/hw/E204_retstack.c`
**Run:** `experiments/E204_run.txt`
**Data:** `experiments/E204_retstack.json`
**Native capture:** `experiments/E204_retstack.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The predictor set has the conditional branch (E196 live at `r`), DRAM (E196 marginal), TLB
(E198 null), BTB (E201 null), prefetcher (E202 null), and store buffer (E203 null). The
return-stack buffer is the next predictor: the orbit low four bits set a recursion depth, and
the RSB predicts the return addresses.

## 2. The measurement

```text
mode      mean      std       bin 8  bin/median  phase
rsb       25222.6   12161.8   2.27   -0.755
rsb_null  13357.5    2338.9   1.05   +1.126
```

The RSB orbit bin is `2.27x` its median; the shuffled null is `1.05x`; the ratio is `2.16`.
The RSB carries the orbit at `M/r=8`. The RSB timing is variable (`std/mean 0.48`), and the
null is much tighter.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.508
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The RSB is the second live predictor after the conditional branch. It is `O(r)`: the
recursion-depth pattern length is `r`. The next test is whether the RSB pattern compresses to
`poly(log N)`, as E197 asked of the conditional branch.

Verdict: `RSB_TIMING_ORBIT_BIN_LIVE`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the RSB live, the orbit bin above the null, the variability, the host
oracle, the random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the RSB orbit bin is live at r; the next test is its log-N compression
tape-native loop: orbit -> recursion depth -> RSB timing -> FFT at M/r -> null
repro: python3 experiments/E205_rsb_log.py (planned)
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The RSB is `O(r)`. No general RSA break and no `poly(log N)` route. No jackpot.
