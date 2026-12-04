# PREREG E211 - the device-native modular exponentiation for order finding

**Status:** declared before the run. The device mode 8 is built; the test has not run.

**Frame:** bridge

**Carrier:** qemu_phase
**Geometry:** the qemu_phase_tape mode 8 computes `a^x mod N` on the phase tape for
`x=0..M-1`; the phase cells are `round(2^32 * a^x mod N / N)`; the host reads the phases and
the FFT/continued fraction recovers `r`
**Repro:** python3 experiments/E211_qemu_arith_order.py
**Hardware dependency:** none (QEMU virtual device)

**Construction inputs:** the public modulus `N`, the public base `a`, the public length
`M=512`, and the device register writes. The construction path contains no `pow` and no orbit
table; the device computes the orbit.

**Verification inputs:** the phase readback, the device orbit against `pow(a,x,N)`, the FFT
and continued-fraction order, `pow(a,r,N)==1`, the factors from `r`, the shuffled null, the
digest before and after RESTORE, and the no-jackpot clause.

**Hypothesis:** the device computes the public orbit and the phase readout recovers the order
at the same cost as the host-computed E68b map (`M=512` samples, `O(r)` in the worst case).
The arithmetic is computed, not supplied; the cost is still not `poly(log N)`.

**Predicted outcome:** all four cases recover `r`; the device orbit matches `pow`; the
shuffled null does not recover the same order; RESTORE clears the tape.

**Falsification:** any case fails to recover `r`; the device orbit differs from `pow`; the
null recovers `r`; RESTORE leaves residue.

## Tests

```text
T1  the device status is done and error-free.
T2  the device orbit matches pow(a,x,N) for every x.
T3  the FFT/CF recovers a valid order.
T4  r gives the factors.
T5  the construction path contains no pow or **.
T6  the shuffled null does not recover the same order.
T7  RESTORE clears the phases and the digest.
T8  no general RSA break; no poly(log N) route.
```
