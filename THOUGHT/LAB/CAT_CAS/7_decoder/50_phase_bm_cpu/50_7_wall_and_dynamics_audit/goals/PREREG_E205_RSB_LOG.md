# PREREG E205 - the poly(log N) RSB compression test

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` strided by `R/L` for L=8/16/32; the recursion depth from
the low four bits; 512 start phases; the expected bin `M/L`
**Repro:** python3 experiments/E205_rsb_log.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E205_rsb_log.csv` capture; the strided orbit; the
shuffled nulls; the QEMU mode 7.

**Verification inputs:** the reduced-length RSB bins; the nulls; the host oracle; the random;
the SHAs.

**Hypothesis:** the RSB signal compresses to `2 log N` (L=16); the other lengths are null.

**Predicted outcome:** the L=16 bin above its null; the L=8/32 bins at their nulls; the host
oracle 1.00; the random 0.50.

**Falsification:** all reduced-length bins at their nulls; no compression.

## Tests

```text
T1  the L=8 RSB bin is not above its null.
T2  the L=16 (2 log N) RSB bin is above its null (>=2x).
T3  the L=32 RSB bin is not above its null.
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
