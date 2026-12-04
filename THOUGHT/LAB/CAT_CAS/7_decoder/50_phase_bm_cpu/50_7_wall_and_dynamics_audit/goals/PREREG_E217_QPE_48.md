# PREREG E217 - the 48-qubit packed nested tape QPE

**Status:** declared before the run; the 45-qubit E215 tape run is still in flight.

**Frame:** bridge

**Carrier:** catalytic_tape
**Geometry:** the full Q complex64 array on two tape files; the nested six-step FFT
`Q=N1*N2=2^16*2^16`; the packed 4-bit group index (r=16); the float32 power spectrum;
`Q=2^32` at N=65535
**Repro:** python3 experiments/E217_qpe_48.py
**Hardware dependency:** none for the tape run; the RSA-2048 general break needs the
fault-tolerant 4098-logical / 6-20M-physical machine

**Construction inputs:** the public modulus `N=65535`, the public base `a=2`, `t=2n=32`,
`w=n=16`, the six-step split `N1=N2=2^16`, and the tape directory. No order and no factor
enter the construction.

**Verification inputs:** the RESULT line, the marginal sum, the continued-fraction order, the
gate and qubit counts, the dense bytes, the tape bytes, the free-space delta, the measured
RSS, and the no-jackpot clause.

**Hypothesis:** the 48-qubit packed tape run recovers `r=16` with success at least 0.999; the
marginal sums to 1 within 1e-4 (float32 power); the tape is 64 GiB; the free space is restored
to within 0.1 GiB; the RAM stays under 20 GiB; the gates are 8720; the simulated state is 48
qubits and the compiled circuit is 34. The dense state is 4 PiB.

**Predicted outcome:** the packed 4-bit group index and the float32 power carry the QPE
without the dense state; the tape expands the memory to 64 GiB; the free space returns.

**Falsification:** a success below 0.999; a marginal sum off by more than 1e-4; a free-space
delta above 0.1 GiB; a tape or RSS value outside the model; a gate or qubit count outside the
model.

## Tests

```text
T1  N=65535: the order is 16.
T2  the packed marginal sums to 1 within 1e-4.
T3  the packed QPE recovers r.
T4  the dense state is 4 PiB.
T5  the tape is 64 GiB and the free-space delta is under 0.1 GiB.
T6  the RSS is under 20 GiB.
T7  the gate count is 8720; the simulated qubits are 48; the compiled are 34.
T8  no general RSA break; the tape expands the classical memory, not the quantum register.
```
