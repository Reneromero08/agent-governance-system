# PREREG E215 - the 45-qubit QPE on the catalytic tape

**Status:** declared before the 45-qubit tape result is recorded. The 42-qubit double and
39-qubit tape validation are calibration.

**Frame:** bridge

**Carrier:** catalytic_tape
**Geometry:** the full Q complex64 array on two tape files; the nested six-step FFT
`Q=N1*N2`; the rows in cache; the blocked transpose; `Q=2^30` at N=32767, `r=15`
**Repro:** python3 experiments/E215_qpe_tape.py
**Hardware dependency:** none for the tape run; the tape is the memory expansion; the
RSA-2048 general break still needs the fault-tolerant 4098-logical / 6-20M-physical machine

**Construction inputs:** the public modulus `N`, the public base `a=2`, `t=2n`, `w=n`, the
six-step split `N1=2^15`, `N2=2^15`, and the tape directory. No order and no factor enter the
construction.

**Verification inputs:** the RESULT line, the marginal sum, the continued-fraction order, the
gate and qubit counts, the dense bytes, the tape bytes, the free-space delta, the measured
RSS, the 42-qubit double cross-check, the 39-qubit tape validation, and the no-jackpot
clause.

**Hypothesis:** the 45-qubit nested tape run recovers `r=15` with success at least 0.999; the
tape files are 17.2 GiB; the free space is restored to within 0.1 GiB; the RAM stays under
12 GiB; the gates are 7215; the simulated state is 45 qubits and the compiled circuit is 32.
The 42-qubit double is the exact cross-check: `r=14`, success 0.9999985, 64 TiB dense. The
39-qubit tape validation is `r=13`, success 0.9999985, 1 GiB tape.

**Predicted outcome:** all three recover their orders; the 45-qubit tape expands the memory
beyond the 17.2 GiB dense FFT array; the free space returns.

**Falsification:** a success below 0.999; a marginal sum off by more than 1e-6; a free-space
delta above 0.1 GiB; a tape or RSS value outside the model; a gate or qubit count outside the
model.

## Tests

```text
T1  N=16383 double: r=14, success >= 0.999, dense 64 TiB.
T2  N=8191 tape: r=13, success >= 0.999, tape 1 GiB, free restored.
T3  N=32767 tape: r=15, success >= 0.999, dense 512 TiB.
T4  the 45-qubit tape is 17.2 GiB and the free-space delta is under 0.1 GiB.
T5  the 45-qubit RSS is under 12 GiB.
T6  the gate counts are 5894/4745/7215; the qubits are 42/39/45; the compiled are 30/28/32.
T7  no general RSA break; the tape expands the classical memory, not the quantum register.
```
