# PREREG E227 - lazy reduction on the redundant accumulator

**Status:** declared before the E227 run.

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

**Carrier:** software_orbit
**Geometry:** the window terms `(w*c*32^j) mod N` accumulated without per-window reduction;
the accumulator bounded by `windows*N < 2^b N`; `b` deferred conditional subtracts of
`N*2^j`; a clean add at `2n` CCX and a dirty-corrected add at `2n+3n`
**Repro:** python3 experiments/E227_lazy_reduction.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public `N`, random `c` and `x`, `k=5`, the seed. No factor enters.

**Verification inputs:** `c*x mod N`, the window count, `b`, the lazy cost, and Design A/B.

**Hypothesis:** the lazy multiplier is exact; the clean and dirty-corrected trajectories fit
Design A at n=2048.

**Falsification:** a multiplication mismatch; either trajectory above Design A.

## Tests

```text
T1  the lazy multiplier matches big integers.
T2  the clean lazy trajectory fits Design A.
T3  the dirty-corrected lazy trajectory fits Design A.
T4  no general RSA break; a multiplier model only.
```
