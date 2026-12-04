# E206 - the RSB high-bit compression test

**Prereg:** `goals/PREREG_E206_RSB_HIGH.md`
**Code:** `experiments/E206_rsb_high.py`,
`experiments/hw/E206_rsb_high.c`
**Run:** `experiments/E206_run.txt`
**Data:** `experiments/E206_rsb_high.json`
**Native capture:** `experiments/E206_rsb_high.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E205 found the low-bit RSB pattern compresses to `2 log N`. E206 asks whether the high four
bits do the same; if they do, the combined low+high pattern is a `4 log N` carrier of the full
8-bit orbit.

## 2. The measurement

```text
mode            mean      std      bin 32  bin/median  phase
rsb_high        29860.6   9387.5   1.26    -1.496
rsb_high_null   15510.0   2008.2   1.29    +2.318
```

The high-bit RSB bin is `1.26x` its median; the shuffled null is `1.29x`. There is no
high-bit signal. The low-bit pattern (E205) does compress; the high bits do not.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.531
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The low-bit depth pattern compresses at `2 log N`; the high-bit depth pattern does not. The
full 8-bit orbit is not a `4 log N` carrier. The full order remains `O(r)`. The combined test
is moot: one half has no signal.

Verdict: `RSB_HIGH_BITS_NO_2LOG_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the high-bit live, the bin, the variability, the host oracle, the random
control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the high-bit RSB does not compress at 2 log N; only the low-bit half does
tape-native loop: orbit high bits -> recursion depth -> RSB timing -> FFT at M/16 -> null
repro: python3 experiments/E206_rsb_high.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next route is the next unmapped predictor, not the combined 4 log N. No general RSA break
and no poly(log N) order route. No jackpot.
