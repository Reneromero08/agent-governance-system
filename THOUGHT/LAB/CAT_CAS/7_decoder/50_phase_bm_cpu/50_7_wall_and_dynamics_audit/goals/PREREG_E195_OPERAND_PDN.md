# PREREG E195 - the operand-dependent PDN magnitude FFT

**Status:** declared before the native run. The native capture is on the Phenom; the FFT
and QEMU controls are local.

**Frame:** readout

**OFF-FRAME:** a physical power-delivery test. It resolves an FFT peak; it does not carry a
family.

**Carrier:** mixed
**Geometry:** sender phase 0; the MAC operands `3^x mod 256`; 512 start phases; the lock-in
magnitude at 200 Hz; the FFT over the start phase; the orbit period `r=64` at bin `M/r=8`
**Repro:** python3 experiments/E195_operand_pdn.py
**Hardware dependency:** optional (native capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E195_ops.csv` capture; the orbit operands; the shuffled
operand null; the QEMU mode 7.

**Verification inputs:** the preflight ratio; the FFT peak and the expected bin; the null;
the native/null phase sign; the host oracle; the random; the SHAs.

**Hypothesis:** the operand-dependent PDN magnitude carries the orbit period at bin `M/r`;
the shuffled null does not.

**Predicted outcome:** the orbit bin 8 above its noise floor; the null at the floor; the
host oracle 1.00; the random 0.50.

**Falsification:** the orbit bin 8 at the noise floor; the null comparable; no phase-sign
selectivity.

## Tests

```text
T1  the native preflight is live (ratio > 1.5).
T2  the expected orbit bin is at the noise floor (<=1.5x its median).
T3  the native orbit phase sign is the same as the null (no hidden-order sign).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
