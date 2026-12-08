# E194 - the end-to-end native phase oracle

**Prereg:** `goals/PREREG_E194_NATIVE_PHASE_ORACLE.md`
**Code:** `experiments/E194_native_phase_oracle.py`
**Native captures:** `experiments/E193_native*.csv`
**Run:** `experiments/E194_run.txt`
**Data:** `experiments/E194_native_phase_oracle.json`

**Frame:** bridge. It carries the native phase sign and the end-to-end label.

---

## 1. Why this run exists

E193 showed the native amplitude is at chance and the native phase is the sender's label at
0.98. E194 feeds the native phase sign into QEMU mode 7 and measures the end-to-end
`d` vs `N-d` accuracy against the host oracle and the random control.

## 2. The measurement

```text
capture/mode              near_pi  majority  native  predicted  base
E193_native hidden         0.976    1.000     0.595    0.595     0.595
E193_native public         0.952    1.000     0.333    0.333     0.667
E193_native_amp2 hidden    1.000    1.000     0.595    0.595     0.595
E193_native_amp2 public    0.952    1.000     0.333    0.333     0.667

representative: native 0.595, oracle 1.000, random 0.502
```

The native phase sign is constant (`majority 1.000`). The end-to-end accuracy is exactly
the predicted-class fraction: `0.595` for the hidden capture (25 negative of 42), `0.333` for
the public capture (14 negative of 42). The public native accuracy is *below* the majority
base `0.667`. There is no per-trial hidden-d signal.

## 3. What it means

The native phase is a sender-label writer. It is live at 0.98 near pi, the QEMU device
faithfully labels it, and the only 1.00 is the host-written oracle. The end-to-end accuracy
is the class balance, not the hidden orientation.

The physical phase oracle is easy; the public preparation is the wall. The native phase does
not break it.

Verdict: `NATIVE_PHASE_SENDER_LABEL_ONLY_END_TO_END`.

## 4. Checks

```text
PASS  10/10
```

The checks cover the phase fidelity, the constant sender label, the predicted-class
identity, the host oracle, the random control, the device fidelity, the SHAs, the E153 null,
and the no-jackpot clause.

## 5. The next route

The native amplitude is at chance; the native phase is the sender's label; the E153 hidden
control is below its null. The remaining physical channels are the arithmetic drive (E159,
negative), the audio FM (E170, negative), and the cache/address (E165, negative). No
physical channel has shown a hidden-d coupling. The public preparation remains the wall.

## Next step

```text
carrier: mixed
geometry: the native phase is the sender's label at 0.98; the end-to-end accuracy is the predicted-class fraction
tape-native loop: native phase -> sign -> mode 7 -> label -> SHA verify
repro: python3 experiments/E194_native_phase_oracle.py
hardware dependency: optional (native capture from the Phenom; QEMU local)
```

No general RSA break and no poly(log N) route. No jackpot.
