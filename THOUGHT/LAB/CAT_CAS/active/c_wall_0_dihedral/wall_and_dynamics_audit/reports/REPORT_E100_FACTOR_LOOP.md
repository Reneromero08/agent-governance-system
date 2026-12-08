# E100 - the self-seeded loop on the factoring constraint

**Prereg:** `goals/PREREG_E100_FACTOR_LOOP.md`
**Code:** `experiments/E100_factor_loop.py`
**Run:** `experiments/E100_run.txt`
**Data:** `experiments/E100_factor_loop.json`

**Frame:** readout, OFF-FRAME. It measures the tape-native WalkSAT loop on the
multiplier CNF; it is a wall measurement.

---

## 1. The object

```text
N = p q, p and q odd m-bit primes.
CNF: bit-vector multiplier p*q=N (Tseitin AND/XOR/OR, ripple-carry adders).
Tape: E23 catalytic tape, one cell per CNF variable; cell v-1 low bit = variable v.
Loop: WalkSAT from the dirty tape assignment, no planted solution.
Flip: (v-1, +/-1) tape increment, recorded in the program.
Restoration: uncompute the flip program; SHA-256 digest must match.
```

## 2. The run

```text
m=4 N=143   p=13 q=11  vars=144 clauses=444  pycosat=True success=0/2 restore=2/2 best=None 3.59s
m=4 N=143   p=11 q=13  vars=144 clauses=444  pycosat=True success=0/2 restore=2/2 best=None 3.55s
m=4 N=143   p=13 q=11  vars=144 clauses=444  pycosat=True success=0/2 restore=2/2 best=None 3.59s
m=5 N=667   p=29 q=23  vars=225 clauses=702  pycosat=True success=0/2 restore=2/2 best=None 5.73s
m=5 N=667   p=23 q=29  vars=225 clauses=702  pycosat=True success=0/2 restore=2/2 best=None 5.75s
m=5 N=527   p=17 q=31  vars=225 clauses=702  pycosat=True success=0/2 restore=2/2 best=None 5.75s
m=6 N=2279  p=43 q=53  vars=324 clauses=1019 pycosat=True success=0/2 restore=2/2 best=None 8.43s
m=6 N=2773  p=59 q=47  vars=324 clauses=1019 pycosat=True success=0/2 restore=2/2 best=None 8.43s
m=6 N=2183  p=59 q=37  vars=324 clauses=1019 pycosat=True success=0/2 restore=2/2 best=None 8.45s
m=7 N=8927  p=79 q=113 vars=441 clauses=1395 pycosat=True success=0/2 restore=2/2 best=None 11.59s
m=7 N=8137  p=79 q=103 vars=441 clauses=1395 pycosat=True success=0/2 restore=2/2 best=None 11.54s
m=7 N=9797  p=97 q=101 vars=441 clauses=1395 pycosat=True success=0/2 restore=2/2 best=None 11.60s
m=8 N=34571 p=191 q=181 vars=576 clauses=1830 pycosat=True success=0/2 restore=2/2 best=None 15.28s
m=8 N=39913 p=167 q=239 vars=576 clauses=1830 pycosat=True success=0/2 restore=2/2 best=None 15.36s
m=8 N=45173 p=199 q=227 vars=576 clauses=1830 pycosat=True success=0/2 restore=2/2 best=None 15.26s
```

```text
success rates: {4: 0.0, 5: 0.0, 6: 0.0, 7: 0.0, 8: 0.0}
best flips:    {4: [], 5: [], 6: [], 7: [], 8: []}
```

Checks 5/6. C4 fails: the prereg predicted m=4 solvable; the loop finds nothing at
m=4 either.

## 3. What it establishes

```text
1  pycosat validates every multiplier CNF: the encoding is correct and satisfiable,
   and the factor verifies. The failure is the search, not the CNF.
2  the tape restores bit-exactly after every attempt: 30/30.
3  the self-seeded WalkSAT does not find the factor at m=4..8, including the smallest
   N=143=11*13. The planted SAT success in E99 does not transfer.
4  the pre-seeded temporal bootstrap's O(M) verify is doing the work; self-seeding is
   a search over the factoring constraint, and this heuristic does not solve it.
5  the tape-native catalytic cycle is real; the factoring search is the wall.
```

The prediction P1 is falsified. This is the honest negative: the self-seeded loop on
the factoring constraint fails at the smallest size, while the tape restoration holds.
