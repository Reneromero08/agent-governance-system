# E103 - the division-circuit encoding at m=6+

**Prereg:** `goals/PREREG_E103_DIVISION.md`
**Code:** `experiments/E103_division.py`, `experiments/e101_walksat.c`
**Run:** `experiments/E103_run.txt`
**Data:** `experiments/E103_division.json`

**Frame:** readout, OFF-FRAME. It tests whether the division encoding moves the E101
m=6 wall; it is a wall measurement.

---

## 1. The object

```text
N = p q, p and q odd m-bit primes.
CNF: restoring long division of N by p:
     R <- 2R + N_i; if R >= p then R <- R - p; final R = 0.
     The divisor p is the search variable; p odd and p > 1.
Search: C WalkSAT, 50 restarts, 20000 flips, 50% noise.
Baseline: pycosat (CDCL) on the same CNF.
Tape: E23 tape; replay the successful flip sequence, extract the divisor, uncompute.
```

## 2. The run

```text
m=6 N=1739  p=47  q=37  vars=673  clauses=2092  pycosat=True (0.002s) C=False flips=0 (11.9s)
m=7 N=12091 p=107 q=113 vars=897  clauses=2804  pycosat=True (0.003s) C=False flips=0 (16.0s)
m=8 N=51983 p=227 q=229 vars=1153 clauses=3620  pycosat=True (0.004s) C=False flips=0 (20.8s)
```

Checks 4/5. C2 fails: the strengthened C search does not solve m=6 with the division
encoding either.

## 3. What it establishes

```text
1  the division CNF is correct: pycosat finds a divisor that divides N for every case.
2  the strengthened local search fails at m=6,7,8 on the division encoding, just as it
   failed on the multiplier encoding (E101).
3  the encoding did not move the wall. The local-search hardness is the constraint,
   not the multiplier-vs-division circuit.
4  no successful flip sequence was produced to replay; the E101 tape replay remains the
   restoration evidence for the successful m=4,5 cases.
```

The division-circuit encoding is a negative: it does not move the m=6 wall. No break.
