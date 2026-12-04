# REPORT E231 - the windowed k=5 lazy multiplier in C

**Frame:** readout

**OFF-FRAME:** a word-level C implementation and a gate-count model. No break.

## What ran

`experiments/hw/e231_wmul.c` and `e231_traj.c` implement the windowed k=5 multiplier with the
lazy reduction directly on the mode 9 limb functions (`m9_add_mod`, `m9_add_raw`, `m9_cmp`,
`m9_sub_raw`). The window table is rebuilt per window from `base = c*32^j mod N`, the window
value is added to an unreduced accumulator, and the accumulator is reduced once at the end.

One multiply and one in-place step at n=2048 against Python big integers:

```text
multiply PASS, in-place x PASS, y zero PASS, 46063 modular additions
```

The full short-DLP trajectory at n=2048 (L1=2054 phase-1 steps, L2=1030 phase-2 steps,
squaring the constants each step):

```text
trajectory PASS, 3084 steps, 142056321 modular additions, 8.5 s
```

The final value matches `g2^(2^L1-1) * x^(-(2^L2-1)) mod N` from Python exactly.

## Budget

The measured additions are word-level operations, not gates. The gate-level windowed lazy
model from E227/E229 stands:

```text
windowed lazy trajectory  2.126e10 CCX   0.71x Design A   fits
schoolbook                1.382e11 CCX   4.61x Design A   fails
```

The C run proves the algorithm and the arithmetic at full size in seconds; the gate-level
cost is the model, and the exact QROM/lookup synthesis for the 5-bit window remains the open
gate-level question.

## Next step

carrier: phase_cavity
geometry: the windowed k=5 multiplier's gate-level table lookup on the 6155-logical tape, with
the verified lazy reduction and dirty adder
tape-native loop: precompute the window table, select and add without reduction, reduce once,
restore the tape
repro: python3 experiments/E230_bit_trajectory.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
