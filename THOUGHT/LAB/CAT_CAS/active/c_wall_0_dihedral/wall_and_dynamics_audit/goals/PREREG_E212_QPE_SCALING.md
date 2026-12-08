# PREREG E212 - the QPE order-finding scaling and the statevector wall

**Status:** declared before the run. The C dense harness is compiled from
`experiments/hw/E212_qpe.c`; the sparse marginal is exact.

**Frame:** bridge

**Carrier:** software_orbit
**Geometry:** the control register `t=2n`, the value register `w=n`, the Hadamards, the
controlled modular multiplications, and the inverse QFT; the peak at `Q/r`
**Repro:** python3 experiments/E212_qpe_scaling.py
**Hardware dependency:** none (host CPU; the C dense harness)

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, `w=n`, and the
circuit. No order and no factor enter the construction.

**Verification inputs:** the dense C statevector, the exact sparse marginal, the
continued-fraction order, the factors, the gate and qubit counts, the dense bytes, and the
no-jackpot clause.

**Hypothesis:** the QPE with `t=2n` recovers `r` at 100% for the six cases; the dense C state
matches the exact sparse marginal; the gate count scales as `n^3`; the simulated state is `3n`
qubits and the compiled circuit is `2n+2`; the dense state is `2^(3n)*16` bytes, fitting
N=323 (2.0 GiB) and hitting the 8 GiB cap at N=1023 (17.2 GiB).

**Predicted outcome:** all six recover `r`; the slope is 2.5..3.5; the dense state fits at
N=323 and not at N=1023.

**Falsification:** any success below 0.999; a dense/sparse mismatch above 1e-10; a slope
outside 2.5..3.5; the dense state at N=323 above the cap.

## Tests

```text
T1  the dense QPE recovers r for every N.
T2  the dense state matches the exact sparse marginal.
T3  the gate count scales as n^3.
T4  the simulated state is 3n qubits; the compiled circuit is 2n+2.
T5  the dense state fits at N=323 but not at N=1023 under the 8 GiB cap.
T6  no general RSA break; the QPE route is poly(log N) but needs the quantum state.
```
