# PREREG E225 - the windowed k=5 multiplier

**Status:** declared before the E225 run.

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

**Carrier:** software_orbit
**Geometry:** the 5-bit window table `w*x mod N` for `w=0..31`; the accumulator
`acc = 32*acc mod N; acc += table[w]`; Cuccaro `2n` CCX per modular addition
**Repro:** python3 experiments/E225_windowed_multiplier.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public `N`, random `c` and `x`, `k=5`, the seed. No factor enters.

**Verification inputs:** `(c*x) mod N` from big integers, the addition counts under the free-
shift and counted-doubling models, and the Design A/B budgets.

**Hypothesis:** the windowed algorithm matches big integers at n=64/256/2048; the optimistic
model fits Design A; the conservative model is reported honestly even if it does not.

**Falsification:** a multiplication mismatch; the optimistic model above Design A.

## Tests

```text
T1  the windowed multiplier matches big integers.
T2  the optimistic trajectory fits Design A.
T3  the conservative trajectory fits Design A.
T4  no general RSA break; a multiplier model only.
```
