# PREREG E204 - the return-stack-buffer timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` low four bits set a recursion depth; 512 start phases;
the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E204_retstack.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E204_retstack.csv` capture; the recursion depth; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the RSB timing live; the orbit bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the RSB learns the orbit's recursion-depth pattern at `M/r`; the shuffled null
does not.

**Predicted outcome:** the RSB bin above the null; the host oracle 1.00; the random 0.50.

**Falsification:** the RSB bin at or below the null; no return-stack signal.

## Tests

```text
T1  the RSB timing is live (mean > 100 cycles).
T2  the RSB orbit bin is above the shuffled null (>=2x).
T3  the RSB timing is variable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
