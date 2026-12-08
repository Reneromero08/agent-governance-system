# PREREG E201 - the BTB timing of the arithmetic orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** hardware_probe
**Geometry:** the orbit `3^x mod 256` selects an indirect branch target from a 256-entry
table; 512 start phases; the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E201_btb.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E201_btb.csv` capture; the orbit; the indirect target
table; the shuffled null; the QEMU mode 7.

**Verification inputs:** the BTB timing live; the orbit bin; the null; the host oracle; the
random; the SHAs.

**Hypothesis:** the BTB learns the orbit's indirect target sequence at `M/r`; the shuffled
null does not.

**Predicted outcome:** if the BTB is live, the orbit bin is above the null; the host oracle
1.00; the random 0.50.

**Falsification:** the BTB orbit bin at or below the null; an unstable timing with no
selective bin.

## Tests

```text
T1  the BTB timing is live (orbit mean > 2x null mean).
T2  the BTB orbit bin is not above the shuffled null.
T3  the BTB orbit timing is unstable (std/mean >= 0.2).
T4  the host-written orbit oracle is 1.00.
T5  the random sign is at chance.
T6  the device is faithful over every secret tape.
T7  every secret tape restores.
T8  no general RSA break; no poly(log N) route.
```
