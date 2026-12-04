# PREREG E197 - the poly(log N) branch-pattern timing

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` strided by `R/L`; branch pattern length `L=8/16/32`
(`log N`, `2 log N`, `4 log N`); 512 start phases; the expected bin `M/L`
**Repro:** python3 experiments/E197_branch_log.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E197_branch_log.csv` capture; the strided orbit; the
shuffled nulls; the QEMU mode 7.

**Verification inputs:** the reduced-length branch bins; the nulls; the host oracle; the
random; the SHAs.

**Hypothesis:** if the E196 branch signal compresses, the `L=8/16/32` bins are above their
nulls; if not, the bins are at the nulls and the `O(r)` wall holds.

**Predicted outcome:** the reduced-length bins at or below the nulls; the host oracle 1.00;
the random 0.50.

**Falsification:** a reduced-length bin above its null; a stable poly(log N) signal.

## Tests

```text
T1  the L=8 branch bin is not above its null.
T2  the L=16 branch bin is not above its null.
T3  the L=32 branch bin is not above its null.
T4  the reduced-length nulls are at or above the noise floor.
T5  the host-written orbit oracle is 1.00.
T6  the random sign is at chance.
T7  the device is faithful over every secret tape.
T8  every secret tape restores.
T9  no general RSA break; no poly(log N) route.
```
