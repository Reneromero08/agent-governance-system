# E99 - the self-seeded catalytic bootstrap on the tape

**Prereg:** `goals/PREREG_E99_SELF_SEEDED.md`
**Code:** `experiments/E99_self_seeded.py`
**Run:** `experiments/E99_run.txt`
**Data:** `experiments/E99_self_seeded.json`

**Frame:** readout, OFF-FRAME. It measures the self-seeded loop on the tape; it is a
wall measurement, not a forward bridge.

---

## 1. The object

```text
Random 3-SAT: N variables, M = 4.3 N clauses, planted solution.
Tape: E23 catalytic tape; cell 0 holds the assignment in its low N bits, dirty random.
Loop: WalkSAT from the dirty assignment, no external pre-seed. Each flip is a tape
      increment (0, +/- 2^i) recorded in the program.
Restoration: uncompute the flip program in reverse; the tape digest must match.
```

## 2. The run

```text
n=16 M= 69 success=10/10 verified=10 restore=10/10 median_flips=26  max=224 2^n/flips=2.52e+03 flips/M=0.38
n=20 M= 86 success=10/10 verified=10 restore=10/10 median_flips=101 max=1351 2^n/flips=1.04e+04 flips/M=1.17
n=24 M=103 success=10/10 verified=10 restore=10/10 median_flips=52  max=872 2^n/flips=3.23e+05 flips/M=0.50
n=28 M=120 success=10/10 verified=10 restore=10/10 median_flips=71  max=526 2^n/flips=3.78e+06 flips/M=0.59
n=32 M=138 success=10/10 verified=10 restore=10/10 median_flips=131 max=342 2^n/flips=3.28e+07 flips/M=0.95
```

Checks 6/6: the loop solves every instance; every solution verifies; every tape restores
bit-exactly; the flips are far below `2^n`; `flips/M` is not constant; the pre-seeded
E17 verify is `O(M)` only because the solution is already on the tape.

## 3. What it establishes

```text
1  the self-seeded loop works from the dirty tape: no external solution is written.
2  the tape is the workspace: every flip is a tape increment, and uncompute restores
   the exact initial digest (50/50).
3  the planted instances are easy: median flips 26-131, flips/M 0.4-1.2, ratio
   2^n/flips up to 3.3e7.
4  this is an easy-instance calibration, not a general SAT solver. The planted
   solution makes the landscape friendly; the trend in flips/M is noisy.
5  the pre-seeded E17 is a cache: it verifies the solution it was given. Self-seeding
   turns the same loop into a search; the flips are the search time.
```

The catalytic cycle is real: dirty tape, computation through the tape, exact
restoration, solution extracted. The self-seeded bootstrap is a local search on the
tape, not a CTC. No break.
