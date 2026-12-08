# PREREG E214 - the sparse QPE at 36/39 qubits and the RSA-2048 ledger

**Status:** declared before the run.

**Frame:** bridge

**Carrier:** software_orbit
**Geometry:** the control register `t=2n`, the value register `w=n`, the Hadamards, the
controlled modular multiplications, and the inverse QFT; `Q=2^24` at N=4095 and `Q=2^26` at
N=8191; the orders are 12 and 13
**Repro:** python3 experiments/E214_qpe_ladder.py
**Hardware dependency:** none for the sparse run; the RSA-2048 general break requires the
fault-tolerant 4098-logical / 6-20M-physical machine

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, `w=n`, and the
circuit. No order and no factor enter the construction.

**Verification inputs:** the C grouped-FFT marginal, the exact sum, the continued-fraction
order, the gate and qubit counts, the dense bytes, the measured sparse RSS, the E52/E70
RSA-2048 resources, and the no-jackpot clause.

**Hypothesis:** the C grouped-FFT marginal sums to 1 and recovers `r` with success at least
0.999 at both N=4095 (36 qubits) and N=8191 (39 qubits); the sparse run stays under 3 GiB while
the dense states would be 1 TiB and 8 TiB; the gate counts are 3756 and 4745; the RSA-2048
ledger is 4098 logical, 6-20M physical, 1.72e10 model gates, `2^6144` dense, `2^4096` sparse,
and the classical sieve `2^117`.

**Predicted outcome:** both recover `r`; the sparse wall is crossed; the ledger states the
hardware gap.

**Falsification:** a success below 0.999; a marginal sum off by more than 1e-9; a sparse RSS
above 3 GiB; a gate or qubit count outside the model; a ledger mismatch.

## Tests

```text
T1  N=4095: the order is 12.
T2  N=4095: the marginal sums to 1.
T3  N=4095: the sparse QPE recovers r.
T4  N=4095: the dense state is over 8 GiB; the sparse run is under 3 GiB.
T5  N=4095: the gate and qubit counts are 3756 and 36/26.
T6  N=8191: the order is 13.
T7  N=8191: the marginal sums to 1.
T8  N=8191: the sparse QPE recovers r.
T9  N=8191: the dense state is over 8 GiB; the sparse run is under 3 GiB.
T10 N=8191: the gate and qubit counts are 4745 and 39/28.
T11 the RSA-2048 ledger has 4098 logical qubits and 6-20M physical.
T12 the RSA-2048 gate model is 1.72e10.
T13 the RSA-2048 dense/sparse exponents are 6144/4096; the sieve is 2^117.
T14 no general RSA break; the QPE route is poly(log N) but needs the fault-tolerant machine.
```
