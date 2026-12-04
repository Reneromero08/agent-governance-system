# REPORT E227 - lazy reduction on the redundant accumulator

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

## What ran

`experiments/E227_lazy_reduction.py`: the window terms `(w*c*32^j) mod N` are accumulated
without a per-window reduction, so the accumulator is bounded by `windows*N < 2^b N`. The
deferred reduction is `b` conditional subtracts of `N*2^j`. Verified against big integers at
n=64/256/2048, twenty trials each, exact 1.000.

## Budget

```text
n=2048  windows 410, b 9
clean add 2n CCX        trajectory 1.070e10   0.36x Design A   fits
dirty add 2n+3n CCX     trajectory 2.624e10   0.87x Design A   fits
```

The dirty-corrected variant still fits, with about 12 percent margin. That is the first
bit-level architecture on this line that survives Design A end to end.

## Device verification at n=2048

`CMD_M9_LAZY=12` reads `ACC = (x_low << n) + y` with the 9-bit redundant high part in
`x[0..8]`, subtracts `N` until `ACC < N`, writes the remainder to `y`, and clears `x`. The
subtraction count is `REG_STEPS`.

```text
8 cases, including ACC = 2^9*N - 1
  remainder exact, x cleared, steps = floor(ACC/N) in 0..511, error = 0
```

The word-level lazy reduction is verified on the real device at full size. The gate-level
`b`-subtract circuit and the dirty-independent adder remain models.

## Dirty-independent adder on the device

`CMD_M9_BITADD_DIRTY=13` runs the Cuccaro add and then subtracts the initial carry from
the sum. At n=2048, all four ancilla states:

```text
anc=0..3  y_out = (y + c) mod 2^2048   independent of the ancilla
          anc restored, CCX = 4096, error = 0
control   CMD_M9_BITADD=10 keeps the carry-in; with anc0=1 the result is one higher
```

The correction is real, not a relabel: the uncorrected command differs by exactly one on the
same input. The device-level adder is now dirty-independent; its gate-level correction circuit
is a model.

## Verdict

Lazy reduction is exact and the redundant accumulator buys the margin that per-window
reduction did not (2.93x over Design A there, 0.36-0.87x here). The word-level lazy reduction is now verified on the device; the
gate-level circuit, the dirty-independent adder, and the bit-level trajectory remain.

## Next step

carrier: phase_cavity
geometry: the gate-level lazy reduction (b conditional subtracts of `N*2^j`) and the
dirty-independent adder on the redundant accumulator
tape-native loop: accumulate the window constants, reduce once at the end, cancel the
carry-in ancilla, restore the tape
repro: python3 experiments/E227_lazy_reduction.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
