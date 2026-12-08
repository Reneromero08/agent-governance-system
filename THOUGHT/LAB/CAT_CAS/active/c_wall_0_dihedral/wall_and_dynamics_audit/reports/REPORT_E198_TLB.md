# E198 - the TLB / page-table-walk timing of the orbit

**Prereg:** `goals/PREREG_E198_TLB.md`
**Code:** `experiments/E198_tlb.py`,
`experiments/hw/E198_tlb.c`
**Run:** `experiments/E198_run.txt`
**Data:** `experiments/E198_tlb.json`
**Native capture:** `experiments/E198_tlb.csv`

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

---

## 1. Why this run exists

The mapped physical set is the native amplitude, phase, arithmetic drive, audio, cache, PDN,
DRAM, and branch. The new layer is the TLB / page-table walk: the same orbit addresses with a
4 KB stride, so the 64-page orbit sits in the TLB and the page-table walk timing is the
channel.

## 2. The measurement

```text
mode      n    mean    std    bin 8  bin/median  phase
tlb       512  3783.6  477.0  1.01   -0.282
tlb_null  512  3575.4   90.7  1.42   +1.738
```

The TLB orbit bin is below its shuffled null. The page-table walk timing does not carry the
orbit at `M/r=8`. The null is at the noise floor.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.539
```

The host oracle is 1.00; the random is at chance. The native TLB channel has no orbit signal.

## 4. What it means

The TLB is a null. The physical set is now mapped:

```text
native amplitude 2x/5x/16x      chance
native phase                    sender label at 0.98
arithmetic phase drive          sender, not arithmetic
audio FM                        faithful phase readout, not hidden d
cache/address                   layout artifact
operand-dependent PDN magnitude noise floor at M/r
DRAM row-buffer                 marginal
branch predictor                live at r, no poly(log N) compression
TLB / page-table walk           null at M/r
```

No hidden-order coupling. The next route is a new mathematical `poly(log N)` re-encoding or
the public/hidden closure. No general RSA break and no `poly(log N)` route.

Verdict: `TLB_TIMING_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  7/7
```

The checks cover the TLB bin, the null floor, the host oracle, the random control, the device
fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: cache_residency
geometry: the TLB orbit bin is at or below the null; the page-table walk does not carry the orbit
tape-native loop: orbit -> TLB timing -> FFT -> null -> SHA verify
repro: python3 experiments/E198_tlb.py
hardware dependency: optional (native timing capture from the Phenom; QEMU local)
```

The physical channel list is exhausted. The next route is a mathematical `poly(log N)`
re-encoding, not another timing run. No jackpot.
