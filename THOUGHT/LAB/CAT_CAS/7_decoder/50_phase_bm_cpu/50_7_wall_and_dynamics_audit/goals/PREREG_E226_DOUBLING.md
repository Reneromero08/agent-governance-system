# PREREG E226 - the gate-level modular doubling

**Status:** declared before the E226 run.

**Frame:** readout

**OFF-FRAME:** a word-level correctness test and a gate-count model. No break.

**Carrier:** software_orbit
**Geometry:** `2a mod N` as a free shift, a Cuccaro subtract of `N` (`2n` CCX + `4n` CNOT),
and `n` Fredkin selection gates (`n` CCX + `2n` CNOT), total `3n` CCX per doubling; the
windowed multiplier with per-window reduction vs a redundant accumulator
**Repro:** python3 experiments/E226_modular_doubling.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public `N`, random `a`, `n`, `k=5`, the seed. No factor enters.

**Verification inputs:** `(2*a) mod N` from big integers, the gate counts, and the Design A/B
budgets.

**Hypothesis:** the doubling is exact; per-window reduction exceeds Design A; the redundant
accumulator fits.

**Falsification:** a doubling mismatch; the redundant accumulator above Design A.

## Tests

```text
T1  the doubling matches big integers.
T2  per-window reduction fits Design A.
T3  the redundant accumulator fits Design A.
T4  no general RSA break; a gate-count model only.
```
