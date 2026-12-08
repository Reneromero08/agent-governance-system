# PREREG E198 - the TLB / page-table-walk timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` through a 256 MB array with a 4 KB stride (256 pages);
512 start phases; the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E198_tlb.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E198_tlb.csv` capture; the orbit addresses; the shuffled
null; the QEMU mode 7.

**Verification inputs:** the TLB bin at `M/r`; the null; the host oracle; the random; the
SHAs.

**Hypothesis:** the TLB page-table-walk timing carries the orbit at `M/r`; the shuffled null
does not.

**Predicted outcome:** the TLB bin above the null; the null at the floor; the host oracle
1.00; the random 0.50.

**Falsification:** the TLB bin at or below the null; no page-table-walk signal.

## Tests

```text
T1  the TLB orbit bin is not above the shuffled null.
T2  the TLB null is at the noise floor (<=1.5x median).
T3  the host-written orbit oracle is 1.00.
T4  the random sign is at chance.
T5  the device is faithful over every secret tape.
T6  every secret tape restores.
T7  no general RSA break; no poly(log N) route.
```
