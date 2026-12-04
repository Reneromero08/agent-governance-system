# REPORT E228 - workspace ledger for the gate-level lazy reduction

**Frame:** readout

**OFF-FRAME:** a resource ledger. No break.

## The constraint

The gate-level lazy reduction needs a compare/select/cleanup workspace. In the current mode 9
tape, `x[n]` and `y[n]` are live registers and only `m9[2n..2n+1]` are free. The accumulator
is `n+b` bits and the scratch is `n+b` bits, so the 2n+2 layout has no room for the circuit
without a research-level in-place synthesis.

## The revised ledger

A scratch register of `n+b` bits gives `3n+b+2` logical qubits at n=2048, b=9:

```text
2n+2 layout     4098 logical   13.14M physical   57.5 h
scratch layout  6155 logical   19.74M physical   86.4 h
delta           +2057 logical  +6.60M physical   +28.9 h
```

The physical estimate uses the d=29 rotated patch (1681 physical per logical) and the same
1.907 factory/routing overhead as Design A. The runtime scales linearly with the logical
count.

## Decision

The gate-level reduction is built on the 6155-qubit revision. The 4098 in-place synthesis
remains an open alternative, but it is a research circuit with no cost estimate, while the
scratch layout is concrete and keeps the verified arithmetic, trajectory, and SHA-256
checkpoint intact.

## Next step

carrier: phase_cavity
geometry: the `3n+b+2 = 6155` logical tape with the `n+b` scratch register, the gate-level
lazy reduction (b conditional subtracts of `N*2^j`), and the dirty-independent adder
tape-native loop: accumulate, compare, conditionally subtract, clean the scratch, restore the
tape
repro: python3 experiments/E228_workspace_ledger.py
hardware dependency: none (QEMU mode 9 device; host CPU)
