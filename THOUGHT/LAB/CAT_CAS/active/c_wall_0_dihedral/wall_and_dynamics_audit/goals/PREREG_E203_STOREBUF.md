# PREREG E203 - the store-buffer timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` drives a volatile store-then-load chain over a 64 KB
buffer; 512 start phases; the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E203_storebuf.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E203_storebuf.csv` capture; the orbit addresses; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the store-buffer timing live; the orbit bin; the null; the host
oracle; the random; the SHAs.

**Hypothesis:** the store buffer / memory disambiguation learns the orbit's store-load
pattern at `M/r`; the shuffled null does not.

**Predicted outcome:** the store-buffer bin above the null; the host oracle 1.00; the random
0.50.

**Falsification:** the store-buffer bin at or below the null; an unstable timing with no
selective bin.

## Tests

```text
T1  the store-buffer timing is live (mean > 100 cycles).
T2  the store-buffer orbit bin is not above the shuffled null.
T3  the store-buffer timing is unstable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
