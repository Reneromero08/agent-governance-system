# E195 - the operand-dependent PDN magnitude FFT

**Prereg:** `goals/PREREG_E195_OPERAND_PDN.md`
**Code:** `experiments/E195_operand_pdn.py`,
`experiments/hw/chiral/E195_ops.c`
**Run:** `experiments/E195_run.txt`
**Data:** `experiments/E195_operand_pdn.json`
**Native capture:** `experiments/E195_ops.csv`

**Frame:** readout

**OFF-FRAME:** a physical power-delivery test. It resolves an FFT peak; it does not carry a
family.

---

## 1. Why this run exists

The closed physical channels are the native amplitude, the native phase, the arithmetic
phase drive, the audio FM, and the cache/address. The new channel is the operand-dependent
power: the sender phase is fixed at 0, the MAC operands are the arithmetic orbit
`3^x mod 256`, and the lock-in magnitude is measured over 512 start phases. The orbit period
`r=64` should appear at bin `M/r=8` if the power delivery carries the data.

## 2. The measurement

```text
mode      n    mean    std     peak bin  peak/median  bin 8  bin8/median
orbit     512  0.2577  0.0383   210       7.89         0.536  1.00
null      512  0.2549  0.0374    70       9.41         0.196  0.49
```

The expected orbit bin is at the orbit's own noise floor (`1.00x` its median). The null's
bin is below its floor (`0.49x`). The maximum peaks are at bins 210 and 70, not at the
orbit bin; they are harness noise. The native orbit phase sign equals the null phase sign.
The channel does not carry the orbit.

## 3. The QEMU controls

```text
host-written orbit oracle   1.000
random sign                 0.562
```

The device faithfully labels the host oracle; the random is at chance. The native channel
has no orbit signal to feed.

## 4. What it means

The operand-dependent PDN magnitude is a null. The power delivery at the 200 Hz gate does
not expose the arithmetic orbit at `M/r`. The new physical coupling fails.

The physical channel map is now:

```text
native amplitude 2x/5x/16x      chance
native phase                    sender label at 0.98
arithmetic phase drive          sender, not arithmetic
audio FM                        faithful phase readout, not hidden d
cache/address                   layout artifact
operand-dependent PDN magnitude noise floor at M/r
```

No hidden-order coupling. No general RSA break and no `poly(log N)` route.

Verdict: `OPERAND_PDN_MAGNITUDE_NO_ORBIT_SIGNAL`.

## 5. Checks

```text
PASS  8/8
```

The checks cover the preflight, the noise-floor identity, the null phase sign, the host
oracle, the random control, the device fidelity, the SHAs, and the no-jackpot clause.

## Next step

```text
carrier: mixed
geometry: the operand-dependent PDN magnitude is at the noise floor at M/r; the null is comparable
tape-native loop: ops -> PDN magnitude -> FFT -> no peak -> SHA verify
repro: python3 experiments/E195_operand_pdn.py
hardware dependency: optional (native capture from the Phenom; QEMU local)
```

The next new channel is the DRAM row-buffer / branch-predictor timing of the orbit, not
another PDN amplitude or phase run. No jackpot.
