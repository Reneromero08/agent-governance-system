# REPORT E235 - the surface-code CNOT-load budget

**Frame:** readout

**OFF-FRAME:** a budget model from measured memory scaling. No break.

## The model

A transversal CNOT between two rotated patches is modeled as one code cycle with the memory
logical error per cycle. The p=0.002 surface-code fit from E222 gives the d=29 logical error
at the design rates; the k=4 QROM load is 1.035e11 CNOTs.

```text
p=5e-4   p_L(d29) 1.859e-18   CNOT error 1.9e-7    under 0.127
p=1e-3   p_L(d29) 6.090e-14   CNOT error 6.3e-3    under 0.127
p=2e-3   p_L(d29) 1.996e-09   CNOT error 2.1e2     over
```

At d=29 and 1 us per cycle the load takes 34.7 days serial, about 25 minutes with 2048-way
parallelism. The 13.14M physical qubits supply that parallelism.

## Verdict

The k=4 CNOT load fits the error and time budget at p=5e-4 and p=1e-3. It fails at p=2e-3.
The schedule is a one-cycle memory-equivalent model, not a full lattice-surgery simulation;
that synthesis is the next circuit step.

The n=2048 sampling itself remains a representation barrier: the Griffiths-Niu work register
is 2^2048 amplitudes and cannot be classically materialized. The budget closes the CNOT load;
it does not produce the samples. The machine is required for those.

## Next step

carrier: phase_cavity
geometry: the full lattice-surgery CNOT circuit for the k=4 QROM load at d=29, then the
6155-logical machine
tape-native loop: merge, split, load the window entry, add without reduction, restore
repro: python3 experiments/E235_surface_cnot.py
hardware dependency: required for sampling; representation proof: the work register is 2^n
```
