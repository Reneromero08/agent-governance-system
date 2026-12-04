# PREREG E208 - the RSB middle-slice compression test

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit middle four bits `(ops >> 2) & 15` set a recursion depth; L=16; 512
start phases; the expected bin `M/16=32`
**Repro:** python3 experiments/E208_rsb_mid.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E208_rsb_mid.csv` capture; the middle-bit depth; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the RSB timing live; the middle-bit bin; the null; the host oracle;
the random; the SHAs.

**Hypothesis:** the middle-bit pattern compresses to `2 log N`; if so, the low+middle
combination is the next test.

**Predicted outcome:** if the middle bits are positive, the combination; if null, the full
8-bit orbit remains `O(r)`.

**Falsification:** the middle-bit bin at the null; no middle compression.

## Tests

```text
T1  the middle-bit RSB timing is live (mean > 100 cycles).
T2  the middle-bit RSB bin is not above the null by 2x.
T3  the middle-bit timing is variable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
