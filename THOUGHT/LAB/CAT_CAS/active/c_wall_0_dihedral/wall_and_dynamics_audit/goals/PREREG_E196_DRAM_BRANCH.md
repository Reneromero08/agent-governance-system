# PREREG E196 - the DRAM row-buffer and branch-predictor timing of the orbit

**Status:** declared before the native run. The capture is on the Phenom; the FFT and QEMU
controls are local.

**Frame:** readout

**OFF-FRAME:** a physical timing test. It resolves an FFT bin; it does not carry a family.

**Carrier:** cache_residency
**Geometry:** the orbit `3^x mod 256` through a 256 MB DRAM pointer chase and a
data-dependent branch; 512 start phases; the expected orbit bin `M/r=8`
**Repro:** python3 experiments/E196_dram_branch.py
**Hardware dependency:** optional (native timing capture from the Phenom; QEMU local)

**Construction inputs:** the Phenom `E196_timing.csv` capture; the orbit; the shuffled
nulls; the QEMU mode 7.

**Verification inputs:** the DRAM/branch timing live; the FFT at `M/r`; the null; the phase
sign; the host oracle; the random; the SHAs.

**Hypothesis:** the branch-predictor timing carries the orbit magnitude at `M/r`; the DRAM
row-buffer is marginal; the phase sign is not selective.

**Predicted outcome:** the branch bin above the null; the DRAM marginal; the host oracle
1.00; the random 0.50.

**Falsification:** the branch bin at the noise floor; the DRAM and branch both at the null;
no magnitude signal.

## Tests

```text
T1  the native timing is live (DRAM mean >> branch mean).
T2  the branch orbit bin is above the shuffled null (>=2x).
T3  the branch null bin is at the noise floor (<=1.5x median).
T4  the DRAM orbit bin is above the null (marginal).
T5  the DRAM signal is marginal (<2x the null).
T6  the native branch phase sign is the same as the null.
T7  the host-written orbit oracle is 1.00.
T8  the random sign is at chance.
T9  the device is faithful over every secret tape.
T10 every secret tape restores.
T11 no general RSA break; no poly(log N) route.
```
