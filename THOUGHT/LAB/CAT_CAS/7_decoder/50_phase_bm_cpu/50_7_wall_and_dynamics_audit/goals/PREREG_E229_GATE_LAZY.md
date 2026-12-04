# PREREG E229 - the gate-level lazy reduction

**Status:** declared before the E229 run.

**Frame:** readout

**OFF-FRAME:** a bit-level reversible circuit test and CCX count. No break.

**Carrier:** phase_cavity
**Geometry:** the `n+b` accumulator and `n+b` scratch; per `j=b-1..0`, subtract `N<<j` into
the scratch, Fredkin-select on the carry, subtract ACC from the scratch, add the selected
`+-C`, and store the quotient bit
**Repro:** python3 experiments/E229_lazy_gate.py
**Hardware dependency:** none (host CPU)

**Construction inputs:** the public `N`, accumulator values, `n`, `b`. No factor enters.

**Verification inputs:** `ACC mod N`, the restored scratch, the quotient, and the counts.

**Hypothesis:** the circuit is exact and the scratch returns to zero at n=8 and n=2048.

**Falsification:** any wrong remainder, nonzero scratch, or wrong quotient.

## Tests

```text
T1  exact at n=8 exhaustive.
T2  exact at n=2048 random.
T3  the scratch is restored.
T4  no general RSA break; a circuit test only.
```
