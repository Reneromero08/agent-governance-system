# E196 - the DRAM row-buffer and branch-predictor timing of the orbit

**Prereg:** `goals/PREREG_E196_DRAM_BRANCH.md`
**Code:** `experiments/E196_dram_branch.py`,
`experiments/hw/E196_dram_branch.c`
**Run:** `experiments/E196_run.txt`
**Data:** `experiments/E196_dram_branch.json`
**Native capture:** `experiments/E196_timing.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E195's operand-dependent PDN magnitude was a null. The next new physical channel is the
timing of the orbit through DRAM and the branch predictor: the cache/address channel was a
layout artifact, but the row-buffer hit/miss and the branch-predictor state are different
physical layers.

## 2. The measurement

```text
mode          mean      std      peak  peak/median  bin 8/median  phase
dram          17800.2   1464.4   153   2.15         1.44         -1.738
dram_null     15517.7   12199.0  136   1.27         1.10         +0.713
branch        1037.6    89.5     1     38.95        4.68         -2.412
branch_null   1153.2    19.9     27    2.42         0.73         -0.168
```

The branch-predictor timing at the orbit bin `M/r=8` is `4.68x` its median; the shuffled
null is `0.73x`. The DRAM row-buffer is marginal: `1.44x` against `1.10x`, with a much
noisier null (`std 12199`). The branch phase sign equals the null sign; the magnitude is the
signal, not the orientation.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.531
```

The device faithfully labels the host oracle; the random is at chance. The native branch
magnitude has no sign to feed.

## 4. What it means

The branch predictor is a new physical coupling to the orbit magnitude at `r`. The DRAM
row-buffer is marginal. The length is `r=64`, so the channel is `O(r)`, not `poly(log N)`.
The branch-predictor state cannot scale to `2^2048`. This is a physical side channel at the
same length wall as E68b, not a jackpot route.

Verdict: `BRANCH_TIMING_ORBIT_MAGNITUDE_LIVE_DRAM_MARGINAL`.

## 5. Checks

```text
PASS  11/11
```

The checks cover the timing live, the branch bin above the null, the null floor, the DRAM
marginal band, the phase-sign equality, the host oracle, the random control, the device
fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the branch-predictor timing carries the orbit magnitude at M/r; the DRAM is marginal
tape-native loop: orbit -> branch timing -> FFT -> magnitude -> SHA verify
repro: python3 experiments/E196_dram_branch.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next route is a `poly(log N)` encoding of the branch pattern, not another timing run at
`r`. The `O(r)` wall remains. No jackpot.
