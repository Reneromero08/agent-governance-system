# PREREG E222 - qemu_phase_tape mode 9, the 4098-logical dirty-ancilla QPE

**Status:** declared before the E222 run.

**Frame:** readout

**OFF-FRAME:** verifies a fixed reversible construction and an error budget. It does not
claim a factoring break. The n=2048 arithmetic is checked on sampled basis states; the full
2^4098 amplitude evolution is not simulated.

**Carrier:** phase_cavity
**Geometry:** `2n+2` reversible register: `x[n]`, `y[n]`, two dirty ancilla bits; the controlled
modular multiplier `M_a: (x,y) -> (x, y + a*x mod N)`; the inverse uncompute; the Ekera-Hastad
`t = 1.5n` phase register with classical feed-forward post-processing; the rotated surface
code at distance `d = 7..13` for the error budget
**Repro:** python3 experiments/E222_qemu_mode9_ft_qpe.py
**Hardware dependency:** none for the harness (host CPU, Stim); the QEMU `qemu_phase_tape`
mode 9 device is the target carrier and its C mode is the next integration

**Construction inputs:** the public modulus `N`, the public base `a=2`, the register width `n`,
the window `k_m=5`, the phase width `t=ceil(1.5n)`, the surface-code distance ladder, the
depolarizing rate `p`, and the seed. No factor and no order enters the construction.

**Verification inputs:** the true factors, the true order, the SHA-256 tape checkpoint, the
sampled permutation and restoration counts, the Toffoli budget (3.0e10 Design A, 3.0e9
Design B), the Stim logical error counts, and the no-jackpot clause.

**Hypothesis:** the word-level `M_a` is a permutation on the computational subspace and its
inverse restores the tape byte-for-byte; the dirty ancilla returns to its input; the
schoolbook `t * 2n^2` Toffoli model stays under the Design A budget at `n=2048`; Ekera-Hastad
post-processing at `t=1.5n` succeeds at least as often as `t=n`; the Stim fit extrapolates
below `1e-15` at `d=29`.

**Falsification:** a multiplication error, a round-trip hash mismatch, an ancilla not
restored, a Toffoli model above 3.0e10 at `n=2048`, Ekera-Hastad below `t=n`, or a `d=29`
extrapolation above `1e-15`.

## Tests

```text
T1  M_a and its inverse are exact on sampled basis states at n=16/64/256/2048.
T2  the SHA-256 checkpoint matches after borrow, multiply, uncompute, restore.
T3  the dirty ancilla is unchanged by the round trip.
T4  the schoolbook Toffoli model at n=2048 is under the Design A budget.
T5  Ekera-Hastad at t=1.5n succeeds at least as often as t=n.
T6  the uniform-k null is at most 0.05.
T7  the Stim d=29 extrapolation is below 1e-15.
T8  no general RSA break is claimed from the sampled arithmetic.
```
