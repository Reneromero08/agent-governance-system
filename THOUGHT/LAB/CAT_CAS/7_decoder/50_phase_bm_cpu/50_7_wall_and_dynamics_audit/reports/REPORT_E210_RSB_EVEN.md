# E210 - the RSB even-bit slice compression test

**Prereg:** `goals/PREREG_E210_RSB_EVEN.md`
**Code:** `experiments/E210_rsb_even.py`,
`experiments/hw/E210_rsb_even.c`
**Run:** `experiments/E210_run.txt`
**Data:** `experiments/E210_rsb_even.json`
**Native capture:** `experiments/E210_rsb_even.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

E209 found the odd-bit slice `(ops >> 1) & 0x55` compresses at `2 log N` (3.11x vs null
0.94x). The even-bit slice `ops & 0x55` is the independent partner; together the pair is a
complete 8-bit partition of the orbit. If both slices compress, the odd+even pair is a full
8-bit carrier.

## 2. The measurement

```text
mode            mean      std       bin 32  bin/median  phase
rsb_even        50144.5   2199.2    0.48    -0.485
rsb_even_null   50292.0   1468.6    0.77    -1.982
```

The even-bit RSB bin is `0.48x` its median; the shuffled null is `0.77x`; the ratio is `0.62`,
below the 2x gate. The even slice is a null. The timing is stable (`std/mean 0.044`), so the
null is not a noise artifact.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.531
```

The host oracle is 1.00; the random is at chance.

## 4. What it means

The odd-bit slice compresses; the even-bit slice does not. The odd+even pair is not a full
8-bit carrier. The RSB slice map is now complete enough:

```text
low four bits (0-3)     2 log N positive (E205, 6.22x vs 1.14x)
odd bits (1,3,5,7)      2 log N positive (E209, 3.11x vs 0.94x)
high four bits (4-7)    2 log N null (E206, 1.26x vs 1.29x)
middle four bits (2-5)  2 log N null (E208, 1.74x vs 1.56x)
even bits (0,2,4,6)     2 log N null (E210, 0.48x vs 0.77x)
```

The positives are the low bits and the odd bits, which share bits 1 and 3. The RSB carries
the low-bit part of the depth pattern; it does not carry the full 8-bit orbit. The carrier is
still supplied by the host: this measures the RSB transfer function, not a computation of `d`
from public data. The public binding remains the wall.

Verdict: `RSB_EVEN_SLICE_NO_2LOG_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the even-bit live, the bin below the 2x gate, the stability, the host
oracle, the random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

The supplied-pattern RSB sweep is exhausted: only the low/odd bits compress, and the even,
middle, and high slices are null. The next run leaves the supplied-depth sweep and returns to
the open question: a public, arithmetic-coupled re-encoding that reaches the quadrature
channel.

```text
carrier: qemu_phase
geometry: the QEMU device computes the public orbit a^x mod N on the phase tape; M phases;
          the host reads the phases and the FFT/continued fraction recovers r
tape-native loop: (N, a, M) -> device modular exponentiation -> phase tape -> host FFT -> r
                  -> factors -> restore
repro: python3 experiments/E211_qemu_arith_order.py (planned)
hardware dependency: none (QEMU phase tape; no host-computed orbit)
```

No jackpot.
