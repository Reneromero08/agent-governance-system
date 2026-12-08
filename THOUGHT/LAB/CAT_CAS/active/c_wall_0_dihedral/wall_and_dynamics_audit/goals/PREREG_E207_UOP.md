# PREREG E207 - the uop-cache / loop-stream timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` strided by R/16 drives a small loop body; 512 start
phases; the expected bin M/16=32
**Repro:** python3 experiments/E207_uop.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E207_uop.csv` capture; the loop body; the shuffled null;
the QEMU mode 7.

**Verification inputs:** the uop/loop timing live; the bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the uop cache / loop stream learns the orbit's loop pattern at M/16; the
shuffled null does not.

**Predicted outcome:** the uop bin above the null; the host oracle 1.00; the random 0.50.

**Falsification:** the uop bin at or below the null; no loop-stream signal.

## Tests

```text
T1  the uop/loop timing is live (mean > 100 cycles).
T2  the uop/loop orbit bin is not above the shuffled null.
T3  the uop/loop timing is tight (std/mean <= 0.1).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
