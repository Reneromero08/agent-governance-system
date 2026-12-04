# E178 - the tape-native dihedral budget test

**Prereg:** `goals/PREREG_E178_DIHEDRAL_BUDGET.md`
**Code:** `experiments/E178_dihedral_budget.py`
**Run:** `experiments/E178_run.txt`
**Data:** `experiments/E178_dihedral_budget.json`

**Frame:** bridge. It carries the full-search, poly-budget, and random-coset-null
families.

---

## 1. Why this run exists

E177 confirms the information half: one coset is at chance, the collection is
information-cheap. E178 measures the compute half on the tape: a poly(n) candidate
budget against the full N search.

## 2. The measurement

```text
N=64    T=128  B=12  full 1.000  budget 0.305  2B/N 0.375  null 0.030
N=128   T=256  B=14  full 1.000  budget 0.225  2B/N 0.219  null 0.005
N=256   T=512  B=16  full 1.000  budget 0.125  2B/N 0.125  null 0.015

tape full    est 112  py 112  read True  restore True  cells 768
tape budget  est 112  py 112  read True  restore True  cells 528
tape null    est 109  py 109  read True  restore True  cells 768
```

## 3. Checks

```text
PASS  11/11
T1    the N=64 full search is >= 0.9.
T2    the N=128 full search is >= 0.9.
T3    the N=256 full search is >= 0.9.
T4    the budget success is within 0.1 of 2B/N for every N.
T5    the budget success decreases with N.
T6    the random-coset null full search is at chance (<= 0.2).
T7    the full-mode tape read matches and restores.
T8    the budget-mode tape read matches and restores.
T9    the null-mode tape read matches and restores.
T10   the tape argmax equals the Python argmax in all three modes.
T11   no jackpot, no general RSA, no poly(log N) claim.
```

## 4. What it means

The full search recovers the slope at every N. The poly(n) budget succeeds at
`0.305 / 0.225 / 0.125` against the `2B/N` prediction `0.375 / 0.219 / 0.125`, and it
falls as N grows. The random-coset null is at chance. The tape carries both searches,
the argmax matches the Python readout, and the tape restores.

This is the compute half of the wall, measured rather than asserted. Together with
E177, the dihedral wall is now mapped end-to-end on the tape: one coset `I/2`, the
collection information-cheap, and recovery a budget-limited search where the poly
budget fails as `~2B/N`.

Verdict: `DIHEDRAL_COMPUTE_WALL_CONFIRMED`.

## 5. The wall

```text
1  the full search recovers at N=64/128/256.
2  the poly budget succeeds at ~2B/N and falls with N.
3  the random-coset null is at chance.
4  the tape carries the full and budget searches and restores.
5  the wall is compute, not information.
6  no general RSA break; no poly(log N) order route.
```

## Next step

```text
carrier: catalytic_tape
geometry: the dihedral coset tape with a relaxation access model
tape-native loop: borrow -> disturb -> relax -> invariant -> uncompute -> SHA verify
repro: python3 experiments/E179_relaxation_access.py (planned)
hardware dependency: none
```

The dihedral wall is mapped end-to-end on the tape. The next probe is a different
access model, the fixed-point / relaxation map, not a larger budget or a larger tape.

No jackpot.
