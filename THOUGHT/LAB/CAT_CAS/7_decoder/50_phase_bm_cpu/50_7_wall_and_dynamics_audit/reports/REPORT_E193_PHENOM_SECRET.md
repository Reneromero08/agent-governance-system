# E193 - the Phenom secret source

**Prereg:** `goals/PREREG_E193_PHENOM_SECRET.md`
**Code:** `experiments/E193_phenom_secret.py`
**Native captures:** `experiments/E193_native.csv`, `E193_native_amp.csv`,
`E193_native_amp2.csv`, `E193_native_rates.csv`
**Run:** `experiments/E193_run.txt`
**Data:** `experiments/E193_phenom_secret.json`

**Frame:** bridge. It carries the native amplitude sign and the native phase.

---

## 1. Why this run exists

E190 showed the secret oracle is the only 1.00 channel. The Phenom is a physical source
that is outside the public-table model. The E151 hidden magnitude AUC 0.684 was above
chance, so the question was whether the native amplitude reads the hidden orientation, or
whether the phase/candidate-order confounds it.

## 2. The native iterations

The E151 source forced `d0 < N/2`, so the negative orientation was excluded. E193 removed
that restriction and ran both orientations, then moved the marker to the same phase and
into the linear range.

```text
capture              mode              combined   pos     neg     near_pi
phase-difference     hidden_positive    0.452    0.765   0.240   0.976
same-phase 16x sat   hidden_amp         0.500    0.760   0.118   0.000
same-phase 16x lin   hidden_amp         0.524    0.520   0.529   0.000
same-phase 5x lin    hidden_amp5        0.548    0.625   0.444   0.024
same-phase 2x lin    hidden_amp2x       0.476    0.591   0.350   0.000
public phase         public             0.452    0.500   0.357   0.905
```

The phase-difference capture shows the confound directly: the positive orientation is
0.765, the negative 0.240, and the combined is 0.452. The candidate's phase dominates the
magnitude. At the same phase, the 16x saturated marker gives 0.500 (the drive is
saturated); the 16x linear marker gives 0.524; the 5x gives 0.548; the 2x gives 0.476. The
native amplitude is at chance. The phase channel is live at 0.905-1.000 near pi, but it is
the sender's label.

## 3. The QEMU hybrid

```text
native amplitude sign -> mode 7   0.571
host-written +a/-a oracle         1.000
random sign                       0.548
```

The device faithfully reproduces the native sign. The only 1.00 is the host-written
oracle.

## 4. What it means

The Phenom native amplitude does not carry the hidden orientation. The E151 hidden-positive
0.684 was the phase/candidate-order confound, not a hidden-d read. The native phase is the
sender's label at 0.98; it is a physical oracle writer, not a hidden-d source. The E153
native-half hidden control is below its null95 (0.611 vs 0.679).

The physical oracle is easy: the native phase carries the sender's label at 0.98, and the
QEMU mode 7 carries it at 1.00 when written. The hard part is the public preparation. The
Phenom does not supply it.

Verdict: `PHENOM_AMPLITUDE_AT_CHANCE_PHASE_SENDER_LABEL_ONLY`.

## 5. Checks

```text
PASS  11/11
```

The checks cover the phase fidelity, the native amplitude chance, the sender-label phase,
the QEMU hybrid, the host oracle, the random null, the device fidelity, the SHAs, the E153
null, the E151 confound, and the no-jackpot clause.

## 6. The next iteration

The amplitude route is closed across 2x/5x/16x. The remaining physical channels are the
arithmetic-orbit quadrature (E159, negative), the audio FM (E170, negative), and the
cache/address (E165, negative). The only live physical channel is the sender's phase
(0.98), which is an oracle.

The next new idea is not another amplitude ratio. It is a physical process that couples to
the hidden order without the sender writing the phase. The Phenom's native phase follows
the sender, not the arithmetic; E159 already showed that. The public preparation remains
the wall.

## Next step

```text
carrier: mixed
geometry: the native amplitude is at chance; the phase is the sender's label at 0.98
tape-native loop: native capture -> sign -> mode 7 -> label -> SHA verify
repro: python3 experiments/E193_phenom_secret.py
hardware dependency: optional (native capture from the Phenom; QEMU local)
```

No general RSA break and no poly(log N) route. No jackpot.
