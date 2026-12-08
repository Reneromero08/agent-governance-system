# PREREG E206 - the RSB high-bit compression test

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit high four bits set a recursion depth; L=16; 512 start phases; the
expected bin `M/16=32`
**Repro:** python3 experiments/E206_rsb_high.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E206_rsb_high.csv` capture; the high-bit depth; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the RSB timing live; the high-bit bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the high-bit pattern compresses to `2 log N` as the low-bit pattern does; if
so, the combined low+high is a `4 log N` carrier.

**Predicted outcome:** if the high bits are positive, the combined test; if null, the full
order remains `O(r)`.

**Falsification:** the high-bit bin at the null; no high-bit compression.

## Tests

```text
T1  the high-bit RSB timing is live (mean > 100 cycles).
T2  the high-bit RSB bin is not above the shuffled null.
T3  the high-bit timing is variable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
