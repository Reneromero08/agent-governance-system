# PREREG E213 - the exact sparse QPE beyond the dense wall

**Status:** declared before the run.

**Frame:** bridge

**Carrier:** software_orbit
**Geometry:** the control register `t=2n`, the value register `w=n`, the Hadamards, the
controlled modular multiplications, and the inverse QFT; `Q=2^20` at N=1023 and `Q=2^22` at
N=2047; the orders are 10 and 11
**Repro:** python3 experiments/E213_qpe_large.py
**Hardware dependency:** none (host CPU; exact sparse marginal)

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, `w=n`, and the
circuit. No order and no factor enter the construction.

**Verification inputs:** the exact sparse marginal, the continued-fraction order, the factors,
the gate and qubit counts, the dense bytes, the measured sparse RSS, and the no-jackpot
clause.

**Hypothesis:** the sparse marginal sums to 1 and recovers `r` with success at least 0.999 at
both N=1023 (30 qubits) and N=2047 (33 qubits); the sparse run stays under 1 GiB while the
dense state would be 16.0 and 128.0 GiB; the gate counts are 2210 and 2915; the simulated
qubits are 30 and 33; the compiled circuit is 22 and 24.

**Predicted outcome:** both recover `r`; the dense wall is crossed without the dense array.

**Falsification:** a success below 0.999; a marginal sum off by more than 1e-9; a sparse RSS
above 1 GiB; a gate or qubit count outside the model.

## Tests

```text
T1  N=1023: the order is 10.
T2  N=1023: the sparse marginal sums to 1.
T3  N=1023: the sparse QPE recovers r.
T4  N=1023: the dense state is over 8 GiB; the sparse run is under 1 GiB.
T5  N=2047: the order is 11.
T6  N=2047: the sparse marginal sums to 1.
T7  N=2047: the sparse QPE recovers r.
T8  N=2047: the dense state is over 8 GiB; the sparse run is under 1 GiB.
T9  the gate counts are 2210/2915; the qubits are 30/33; the compiled circuit is 22/24.
T10 no general RSA break; the QPE route is poly(log N) but quantum.
```
