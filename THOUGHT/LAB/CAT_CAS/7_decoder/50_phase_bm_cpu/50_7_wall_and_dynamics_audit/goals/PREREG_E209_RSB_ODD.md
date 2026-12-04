# PREREG E209 - the RSB odd-bit slice compression test

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit odd bits `(ops >> 1) & 0x55` set a recursion depth; L=16; 512 start
phases; the expected bin `M/16=32`
**Repro:** python3 experiments/E209_rsb_odd.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E209_rsb_odd.csv` capture; the odd-bit depth; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the RSB timing live; the odd-bit bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the odd-bit pattern compresses to `2 log N`; if so, the even-bit slice is the
independent partner and the pair is a full 8-bit carrier.

**Predicted outcome:** if the odd bits are positive, the even-bit slice; if null, the odd
slice joins the high and middle nulls.

**Falsification:** the odd-bit bin at the null; no odd-bit compression.

## Tests

```text
T1  the odd-bit RSB timing is live (mean > 100 cycles).
T2  the odd-bit RSB bin is above the null by 2x.
T3  the odd-bit timing is variable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
