# PREREG E202 - the hardware-prefetcher timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` as a 128-byte-stride address stream through a 64 MB
array; 512 start phases; the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E202_prefetch.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E202_prefetch.csv` capture; the address stream; the
shuffled null; the QEMU mode 7.

**Verification inputs:** the prefetcher timing live; the orbit bin; the null; the host
oracle; the random; the SHAs.

**Hypothesis:** the prefetcher learns the orbit's stride pattern at `M/r`; the shuffled null
does not.

**Predicted outcome:** the prefetch bin above the null; the host oracle 1.00; the random
0.50.

**Falsification:** the prefetch bin at or below the null; no prefetcher signal.

## Tests

```text
T1  the prefetcher timing is live (mean > 100 cycles).
T2  the prefetcher orbit bin is not above the shuffled null.
T3  the prefetch timing is tighter than the null.
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
