# PREREG E178 - the tape-native dihedral budget test

**Status:** declared before the first E178 run. E177 confirms the information half: one
coset is at chance, the collection is information-cheap. E178 measures the compute half
on the tape: a poly(n) candidate budget against the full N search.

**Frame:** bridge. It carries the full-search, poly-budget, and random-coset-null
families.

**Carrier:** catalytic_tape
**Geometry:** the coset sample tape and the candidate score tape, written for the full
N search and for a poly(n) candidate budget
**Repro:** python3 experiments/E178_dihedral_budget.py
**Hardware dependency:** none

**Construction inputs:** the dihedral group D_N for N=64/128/256, a hidden slope d
(identified up to N-d), T=2N coset samples, the full candidate set, the budget
B=2*ceil(log2 N), and a random-coset null.

**Verification inputs:** the full-search recovery, the budget recovery against 2B/N,
the budget scaling, the null, the tape read/restore, and the tape argmax.

**Hypothesis:** the full search recovers at every N; the poly budget succeeds at
~2B/N and falls with N; the random-coset null is at chance; the tape carries both
searches and restores.

**Predicted outcome:** full >= 0.9 for N=64/128/256; budget within 0.1 of 2B/N and
decreasing; null <= 0.2; the tape restores in the full, budget, and null modes.

## The object

```text
N              64, 128, 256
T              2N samples
B              2*ceil(log2 N) = 12, 14, 16
full           score all N candidates; recovery >= 0.9
budget         score B random candidates; success ~ 2B/N
null           T=2N samples from a random slope; full search at chance
tape           T sample cells + M score cells; uncompute; SHA-256 restore
```

## Tests

```text
T1  the N=64 full search is >= 0.9.
T2  the N=128 full search is >= 0.9.
T3  the N=256 full search is >= 0.9.
T4  the budget success is within 0.1 of 2B/N for every N.
T5  the budget success decreases with N.
T6  the random-coset null full search is at chance (<= 0.2).
T7  the full-mode tape read matches and restores.
T8  the budget-mode tape read matches and restores.
T9  the null-mode tape read matches and restores.
T10 the tape argmax equals the Python argmax in all three modes.
T11 no jackpot, no general RSA, no poly(log N) claim.
```
