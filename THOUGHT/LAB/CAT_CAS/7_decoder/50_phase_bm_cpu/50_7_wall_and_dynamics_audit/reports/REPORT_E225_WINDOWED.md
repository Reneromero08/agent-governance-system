# REPORT E225 - the windowed k=5 multiplier

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

## What ran

`experiments/E225_windowed_multiplier.py`: the 5-bit window table `w*x mod N` for `w=0..31`
(31 additions), then for each window of `c` from the top, `acc = 32*acc mod N` and
`acc += table[w]`. Twenty random `(c, x)` pairs at n=64/256/2048, with real primes from
OpenSSL at the larger sizes.

```text
n=64    correct 1.000  windows 13   adds 44/109     traj 3.47e7 / 8.61e7
n=256   correct 1.000  windows 52   adds 83/343     traj 2.62e8 / 1.08e9
n=2048  correct 1.000  windows 410  adds 441/2491   traj 1.11e10 / 6.29e10
```

## The CCX finding

The windowed multiplier is not automatically under the Design A budget. Two models bracket
it:

```text
optimistic (shift free)       1.114e10 Toffolis   0.37x Design A   fits
conservative (doubling = add) 6.293e10 Toffolis   2.10x Design A   fails
```

The true count is set by the gate-level conditional doubling: the shift itself is a wire
relabeling, but the reduction `2*acc mod N` needs a conditional subtract of `N` when the top
bit is set. If that subtract costs less than about 0.7 of a full modular add, the conservative
trajectory drops under Design A. That is the decisive synthesis question, not the table.

## Verdict

The windowed algorithm is correct at all three sizes. The optimistic model fits Design A; the
counted-doubling model does not. The next build is the gate-level conditional doubling with
exact CCX, followed by the modular dirty-independent adder and the bit-level trajectory.

## Next step

carrier: phase_cavity
geometry: the gate-level conditional doubling `2*acc mod N` (cyclic shift plus a
controlled subtract of N), then the modular dirty-independent adder, then the 3084-step
trajectory on the bit-level path
tape-native loop: shift the accumulator, conditionally subtract N on the top bit, add the
window table entry, count every CCX, restore the ancilla
repro: python3 experiments/E225_windowed_multiplier.py
hardware dependency: none (host CPU; mode 9 device arithmetic-verified)
