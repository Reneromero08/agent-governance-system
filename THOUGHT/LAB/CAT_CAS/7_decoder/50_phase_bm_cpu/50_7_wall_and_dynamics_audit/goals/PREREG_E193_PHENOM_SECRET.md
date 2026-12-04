# PREREG E193 - the Phenom secret source

**Status:** declared before the QEMU hybrid. The native captures were run on the Phenom
host `catcas`; the QEMU hybrid is local. The phase-difference capture is the E151 repeat;
the same-phase captures are the E193 amplitude isolation.

**Frame:** bridge. It carries the native amplitude sign and the native phase.

**Carrier:** mixed
**Geometry:** the native PDN lock-in magnitude/phase for two candidates; the QEMU mode 7
secret ramp; the dihedral orientation d vs N-d
**Repro:** python3 experiments/E193_phenom_secret.py
**Hardware dependency:** optional (native capture from the Phenom; QEMU local)

**Construction inputs:** `E193_native.csv` (phase difference), `E193_native_amp.csv`
(same-phase 16x saturated), `E193_native_amp2.csv` (same-phase 16x linear),
`E193_native_rates.csv` (same-phase 2x/5x/16x linear); the QEMU mode 7.

**Verification inputs:** the orientation-aware amplitude sign; the near-pi phase fidelity;
the QEMU label; the host oracle; the random null; the SHAs; the E153 native-half null.

**Hypothesis:** the native amplitude reads the 16x marker; the phase is the sender's label.
The E151 hidden-positive 0.684 may be the phase/candidate-order confound; the same-phase
linear test isolates the marker.

**Predicted outcome:** if the marker is read, both orientations > 0.5; if the phase/order
dominates, the positive is high and the negative low, and the combined is ~0.5.

**Falsification:** the native amplitude accuracy > 0.6 for both orientations; the phase
accuracy tracking the hidden d rather than the sender's label; the QEMU hybrid > 0.6.

## Tests

```text
T1  the phase channel is live (near-pi >= 0.9).
T2  the native 16x amplitude is at chance (|acc-0.5| <= 0.1).
T3  the native phase is the sender's label, not the hidden d.
T4  the QEMU hybrid reproduces the native amplitude sign.
T5  the host-written oracle is 1.00.
T6  the random sign is at chance.
T7  the device is faithful over every secret tape.
T8  every secret tape restores.
T9  the E153 native-half hidden control is below its null95.
T10 the E151 hidden-positive 0.684 is a phase/candidate-order confound.
T11 no general RSA break; no poly(log N) route.
```
