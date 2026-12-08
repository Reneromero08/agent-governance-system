# PREREG E235 - the surface-code CNOT-load budget

**Status:** declared before the E235 run.

**Frame:** readout

**OFF-FRAME:** a budget model from measured memory scaling. No break.

**Carrier:** phase_cavity
**Geometry:** one code cycle per CNOT with the memory logical error per cycle; the p=0.002
surface-code fit; the k=4 load of 1.035e11 CNOTs at d=29
**Repro:** python3 experiments/E235_surface_cnot.py
**Hardware dependency:** none for the model; the machine is required for sampling

**Construction inputs:** the public fit and the CNOT count. No factor enters.

**Verification inputs:** p_L(d=29) at p=5e-4/1e-3/2e-3, the CNOT error, and the time.

**Hypothesis:** the design points p=5e-4 and p=1e-3 are under the 0.127 budget; p=2e-3 is
over.

**Falsification:** a design point over budget.

## Tests

```text
T1  p=5e-4 and p=1e-3 are under 0.127.
T2  the time fits with 2048-way parallelism.
T3  no general RSA break; a budget only.
```
