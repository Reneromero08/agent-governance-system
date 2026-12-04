# PREREG E221 - the adelic product-formula falsifier (v2)

**Status:** declared before the v2 run. The v1 pilot (2026-12-03) ran before this file was
written; its 0/8 yield is reported as a pilot, not as a preregistered result.

**Frame:** readout

**OFF-FRAME:** this measures a smooth-relation yield. It does not claim a break.

**Carrier:** software_orbit
**Geometry:** the plain log lattice `L_plain` (factor base logs plus the public `N` target)
against the adelic lattice `L_adelic` (the same rows plus exact `l`-adic residue columns for
the small-prime set `S`), both with an identity coefficient block so a short vector yields
the exponent vector directly
**Repro:** python3 experiments/E221_adelic_cvp.py
**Hardware dependency:** none (host CPU; fpylll LLL/BKZ and Babai CVP)

**Construction inputs:** the public semiprime `N`, the factor-base primes `l_i`, the
small-prime set `S`, the log scale `C`, the coefficient weight `W`, the BKZ block size, and
the enumeration radius. No factor and no order enters the construction.

**Verification inputs:** the E48 QS factor and time, the true factors (verification only), the
per-candidate smoothness, the candidate count, the adelic/plain yield ratio, and the
no-jackpot clause.

**Hypothesis:** the exact `l`-adic congruence rows raise the smooth-relation yield per
candidate over `L_plain` at matched dimension and reduction, because every short vector in
`L_adelic` has `z = prod l_i^e_i - N` divisible by every `s` in `S`, and that divisibility is
worth more than the extra lattice dimension costs.

**Null:** `L_plain` at the same factor base, the same `C`, `W`, reduction, and candidate
count. A yield ratio at or below 1 falsifies the v2 form of the claim at this size.

**Predicted outcome:** at 24-32 bits the adelic yield per candidate is at least 2x the plain
yield once `|S| >= 4`; if it is not, the re-encoding is not doing mechanical work.

**Falsification:** an adelic/plain yield ratio at or below 1 at every tested size; a smooth
relation that does not verify against `N`; a factor found only by the classical E48 QS.

## Tests

```text
T1  E48 QS factors the public N (baseline, verification only).
T2  L_plain and L_adelic reduce at the same dimension and parameters.
T3  the adelic short vectors have z divisible by every s in S.
T4  the plain short vectors have no such forced divisibility.
T5  the adelic yield per candidate exceeds the plain yield per candidate.
T6  any factor recovered from a relation is checked against N.
T7  the run reports its size ladder and caps honestly.
T8  no general RSA break is claimed from a small-N yield.
```
