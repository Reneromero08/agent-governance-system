# REPORT E230 - the bit-level short-DLP trajectory

**Frame:** readout

**OFF-FRAME:** a small bit-level circuit simulation and a gate-count extrapolation. No break.

## Results

`experiments/E230_bit_trajectory.py` applies `x -> c*x mod N` for the phase-1 constants
`g2^(2^s)` and the phase-2 constants `x_inv^(2^s)`, each multiplication as `n` controlled
constant adds with the verified lazy reduction at the end.

```text
n=16  36 steps  exact True  CCX 114840  (3190/step)
n=32  60 steps  exact True  CCX 656220  (10937/step)
```

The final value matches Python big integers exactly at both sizes.

## n=2048 extrapolation

The per-step cost scales as `n^2` (n adds, each O(n)):

```text
schoolbook   1.382e11 CCX   4.61x Design A   fails
windowed    2.126e10 CCX   0.71x Design A   fits
```

The bit-level path must use the windowed lazy multiplier, not the schoolbook conditional-add
chain. This is consistent with the earlier multiplier budget.

## The hard limit on n=2048 sampling

The two-phase Griffiths-Niu loop at n=2048 needs a work register of `2^2048` amplitudes. No
classical host can hold it, and mode 9 stores the tape arithmetic, not the quantum state. The
small-n sampling (n=16/20/24) is the maximum this environment can run; RSA-scale sampling
requires the 6155-logical machine itself. This is a representation barrier, not a missing
script.

## Next step

carrier: phase_cavity
geometry: the windowed bit-level multiplier on the 6155-logical tape, with the verified lazy
reduction and dirty adder; the quantum sampling remains on the physical machine
tape-native loop: accumulate the window constants, reduce once, apply the in-place step,
sample `(j,k)` on the machine
repro: python3 experiments/E230_bit_trajectory.py
hardware dependency: required for n=2048 sampling (2^2048 amplitudes); representation proof:
the Griffiths-Niu work register dimension is 2^n and cannot be classically materialized
