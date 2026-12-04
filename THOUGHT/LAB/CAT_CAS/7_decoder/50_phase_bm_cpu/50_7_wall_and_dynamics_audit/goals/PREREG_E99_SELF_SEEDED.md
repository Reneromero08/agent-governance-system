# PREREG E99 - the self-seeded catalytic bootstrap

**Status:** declared before the formal E99 run.

**Frame:** readout, OFF-FRAME. It measures the self-seeded loop on the tape; it is a
wall measurement, not a forward bridge.

**Claim ceiling:** the self-seeded catalytic loop on random 3-SAT at N=16..32, the flip
count, and the bit-exact restoration. It does not claim a poly-time SAT solver.

## The object

```text
Random 3-SAT: N variables, M = 4.3 N clauses, planted solution (each clause has at
least one true literal under the planted assignment).
Tape: E23 catalytic tape; cell 0 holds the assignment in its low N bits, dirty random.
Loop: WalkSAT from the dirty assignment, no external pre-seed. Each flip is a tape
      increment (0, +/- 2^i) recorded in the program.
Restoration: uncompute the flip program in reverse; the tape digest must match.
```

## Tests

```text
T1  the self-seeded loop finds a satisfying assignment.
T2  uncompute restores the tape bit-exactly (SHA-256 before == after).
T3  the flips are much smaller than 2^N (a throughput ratio > 1).
T4  flips/M grows with N; self-seeding is a search, not the O(M) pre-seeded verify.
T5  the pre-seeded E17 verify is O(M) only because the solution is already on the tape.
```

## Predictions

```text
P1  the loop solves the small instances from the dirty tape.
P2  the flips grow with N; the ratio flips/M is not constant.
P3  the tape restores exactly after the solution is extracted.
P4  self-seeding is local search, not a CTC; the O(M) claim holds only pre-seeded.
```

## Falsifier

A constant or decreasing flips/M, a failed restoration, or a solution found without
search (zero flips).
