# E205 - the poly(log N) RSB compression test

**Prereg:** `goals/PREREG_E205_RSB_LOG.md`
**Code:** `experiments/E205_rsb_log.py`,
`experiments/hw/E205_rsb_log.c`
**Run:** `experiments/E205_run.txt`
**Data:** `experiments/E205_rsb_log.json`
**Native capture:** `experiments/E205_rsb_log.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E204 found the RSB live at `r=64`. E197 found the conditional branch does not compress. E205
asks whether the RSB signal compresses to `L=8/16/32` when the orbit is strided by `R/L`.

## 2. The measurement

```text
L   mode       mean      std      bin  bin/median  phase
8   rsb8       28021.3   21884.2  64   0.55        +2.559
8   rsb8_null  10720.5    6402.8  64   1.84        +3.003
16  rsb16       9358.5    4733.2  32   6.22        -1.111
16  rsb16_null  10801.0    8118.6  32   1.14        +2.348
32  rsb32       9641.2    5947.6  16   0.55        +2.122
32  rsb32_null  10859.5    5066.3  16   1.46        +2.059
```

The L=16 (`2 log N`) bin is `6.22x` its median against the null `1.14x`, a `5.45x` ratio. The
L=8 and L=32 bins are at or below their nulls. The RSB compresses the 16-depth pattern to
`2 log N`.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.484
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The RSB carries the low-four-bit recursion-depth pattern at `2 log N`. The full order `r=64`
is not carried by the low bits; the next test is the high bits / the full orbit. This is the
first `poly(log N)` positive in the predictor set, but it is a depth-pattern channel, not a
general order route.

Verdict: `RSB_COMPRESSES_AT_2_LOG_N`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the L=8 null, the L=16 positive, the L=32 null, the host oracle, the random
control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the RSB compresses the low-four-bit depth pattern to 2 log N; the high bits remain
tape-native loop: strided orbit -> high-bit depth -> RSB timing -> FFT -> null
repro: python3 experiments/E206_rsb_high.py (planned)
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The next test is the high bits of the orbit on the RSB. No general RSA break and no
`poly(log N)` order route yet. No jackpot.
