# REPORT E226 - the gate-level modular doubling

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

## What ran

`experiments/E226_modular_doubling.py`: `2a mod N` verified against big integers at
n=64/256/2048, twenty trials each, exact 1.000.

Decomposition:

```text
shift        a << 1 mod 2^n, top bit t            wire relabel, 0 CCX
subtract     t - N via the Cuccaro MAJ/UMA chain  2n CCX + 4n CNOT
select       swap t and t_sub on the borrow       n CCX + 2n CNOT (Fredkin)
total        3n CCX + 6n CNOT per doubling
```

## The budget

```text
n=2048  one doubling 6144 CCX
        per-window reduction  8.805e10 Toffolis  2.93x Design A   fails
        redundant accumulator 1.036e10 Toffolis  0.35x Design A   fits
```

Per-window modular reduction cannot fit Design A under this decomposition. The windowed
multiplier must keep the accumulator in a redundant range (grow by `log2(k)` bits), defer the
reduction, and pay it once at the end. That is the architectural consequence, not a tuning
detail.

## Verdict

The conditional doubling is exact and costs `3n` CCX. A windowed multiplier that reduces every
window is 2.93x over Design A; a redundant accumulator is 0.35x and fits. The next circuit is
the lazy reduction on the redundant accumulator, then the modular dirty-independent adder, then
the bit-level trajectory.

## Next step

carrier: phase_cavity
geometry: the redundant accumulator (`n + log2 k` bits), the deferred conditional reduction,
and the modular dirty-independent adder
tape-native loop: shift and add the window constants without reducing, reduce once at the end,
restore the ancilla
repro: python3 experiments/E226_modular_doubling.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
