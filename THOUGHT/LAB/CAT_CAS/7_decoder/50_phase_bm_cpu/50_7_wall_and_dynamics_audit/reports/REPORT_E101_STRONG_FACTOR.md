# E101 - the strengthened factoring search at m=4

**Prereg:** `goals/PREREG_E101_STRONG_FACTOR.md`
**Code:** `experiments/E101_strong_factor.py`, `experiments/e101_walksat.c`
**Run:** `experiments/E101_run.txt`
**Data:** `experiments/E101_strong_factor.json`

**Frame:** readout, OFF-FRAME. It separates heuristic failure from constraint hardness
on the factoring CNF; it is a wall measurement.

---

## 1. The object

```text
N = p q, p and q odd m-bit primes.
CNF: bit-vector multiplier p*q=N (same encoding as E100; pycosat validates).
Search: C WalkSAT, 50 restarts, 20000 flips, 50% noise, min-break otherwise.
Baseline: pycosat (CDCL) on the same CNF.
Tape: E23 tape; replay the successful flip sequence, extract p,q, uncompute, digest.
```

## 2. The run

```text
m=4 N=143   vars=144 clauses=444  pycosat=True (0.000s) C=True  flips=1213 (0.6s)  replay=True restore=True
m=5 N=493   vars=225 clauses=702  pycosat=True (0.000s) C=True  flips=4602 (2.2s)  replay=True restore=True
m=6 N=2279  vars=324 clauses=1019 pycosat=True (0.001s) C=False flips=0    (5.9s)
m=7 N=5609  vars=441 clauses=1395 pycosat=True (0.001s) C=False flips=0    (8.1s)
m=8 N=29329 vars=576 clauses=1830 pycosat=True (0.002s) C=False flips=0    (10.6s)
```

Checks 5/5: pycosat solves every CNF and the factor verifies; the strengthened C search
solves m=4; every replay verifies the factor and restores bit-exactly; the profile is
recorded; if m=4 failed, the constraint is CDCL-easy and the heuristic is the wall.

## 3. What it establishes

```text
1  E100's m=4 failure was the heuristic, not the constraint: more restarts/flips/noise
   solve N=143 in 1213 flips.
2  m=5 solves in 4602 flips: +1 bit costs about 3.8x more flips.
3  m=6,7,8 fail within 50 restarts x 20000 flips (1e6 flips); the local-search wall is
   at m=6.
4  the constraint itself is CDCL-easy: pycosat solves every instance in milliseconds.
   The wall is the local search's scaling, not satisfiability.
5  the tape replay of the successful sequence verifies p*q=N and restores bit-exactly.
```

The self-seeded loop is real at m=4,5; the wall is at m=6 for this heuristic. The flip
growth from m=4 to m=5 is 3.8x, and m=6 exceeds 1e6 flips. No poly(log N). No break.
