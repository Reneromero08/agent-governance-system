# PREREG E210 - the RSB even-bit slice compression test

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit even bits `ops & 0x55` set a recursion depth; L=16; 512 start
phases; the expected bin `M/16=32`
**Repro:** python3 experiments/E210_rsb_even.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E210_rsb_even.csv` capture; the even-bit depth; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the RSB timing live; the even-bit bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the even-bit pattern does not compress to `2 log N`; E209 found the odd-bit
slice positive, and the even slice is its independent partner. If the even slice is null, the
odd+even full-byte carrier is not established.

**Predicted outcome:** the even bin at the null; the odd+even combination is not justified.

**Falsification:** the even-bit bin above the null by 2x; then the full-byte carrier is the
next test.

## Tests

```text
T1  the even-bit RSB timing is live (mean > 100 cycles).
T2  the even-bit RSB bin is not above the null by 2x.
T3  the even-bit timing is stable (std/mean <= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
