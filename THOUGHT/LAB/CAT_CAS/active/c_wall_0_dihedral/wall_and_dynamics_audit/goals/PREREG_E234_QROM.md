# PREREG E234 - the gate-level QROM multiplier at k=4

**Status:** declared before the E234 run.

**Frame:** readout

**OFF-FRAME:** a small circuit simulation and a cost table. No break.

**Carrier:** phase_cavity
**Geometry:** the 16-entry QROM per 4-bit window, a 16*4 CCX decoder, a 16*n CNOT load, and a
2m CCX conditional add; the trajectory applies the phase-1 and phase-2 constants
**Repro:** python3 experiments/E234_qrom_traj.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public N, g=3, g2, x, x_inv, k=4. No factor enters.

**Verification inputs:** the final product, the CCX/CNOT counts, and the surface-code price at
CNOT weights 0.01/0.1/1, d=29.

**Hypothesis:** the QROM trajectory matches big integers at n=16/32; the k=4 CCX trajectory
fits Design A; the CNOT load is priced separately.

**Falsification:** a trajectory mismatch; the CCX count above Design A.

## Tests

```text
T1  the QROM trajectory matches big integers.
T2  the k=4 CCX trajectory fits Design A.
T3  no general RSA break; a circuit and price only.
```
