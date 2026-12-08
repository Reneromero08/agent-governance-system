# PREREG E194 - the end-to-end native phase oracle

**Status:** declared before the QEMU hybrid. The native captures are E193's; the QEMU mode 7
is local.

**Frame:** bridge. It carries the native phase sign and the end-to-end label.

**Carrier:** mixed
**Geometry:** the Phenom native I/Q phase per candidate; the QEMU mode 7 secret ramp; the
dihedral orientation d vs N-d
**Repro:** python3 experiments/E194_native_phase_oracle.py
**Hardware dependency:** optional (native capture from the Phenom; QEMU local)

**Construction inputs:** the recorded E193 captures; the native phase sign; the QEMU mode 7.

**Verification inputs:** the near-pi fidelity; the phase-sign majority; the end-to-end
accuracy; the predicted-class fraction; the majority base; the host oracle; the random sign;
the SHAs; the E153 null.

**Hypothesis:** the native phase sign is a constant sender label, so the end-to-end accuracy
is the predicted-class fraction, not the hidden d.

**Predicted outcome:** the phase majority >= 0.9; the native accuracy equals the predicted
fraction; the host oracle 1.00; the random 0.50.

**Falsification:** the native accuracy above the predicted fraction; the phase sign varying
with the hidden orientation.

## Tests

```text
T1  the native phase is live (near-pi >= 0.9).
T2  the native phase sign is a constant sender label (majority >= 0.9).
T3  the end-to-end accuracy is the predicted-class fraction.
T4  the host-written oracle is 1.00.
T5  the random sign is at chance.
T6  every native phase accuracy is its predicted-class fraction.
T7  the device is faithful over every secret tape.
T8  every secret tape restores.
T9  the E153 native-half hidden control is below its null95.
T10 no general RSA break; no poly(log N) route.
```
