# PREREG E100 - the self-seeded loop on the factoring constraint

**Status:** declared before the formal E100 run.

**Frame:** readout, OFF-FRAME. It measures the self-seeded tape loop on the factoring
constraint; it is a wall measurement.

**Claim ceiling:** the success rate, flip count, and bit-exact restoration of a
tape-resident WalkSAT loop on the bit-vector multiplier CNF for m=4..8 bit factors.
No claim of a general factoring algorithm.

## The object

```text
N = p q, p and q odd m-bit primes.
CNF: bit-vector multiplier p*q=N (Tseitin AND/XOR/OR, ripple-carry adders).
Tape: E23 catalytic tape, one cell per CNF variable; cell v-1 low bit = variable v.
Loop: WalkSAT from the dirty tape assignment, no planted solution.
Flip: (v-1, +/-1) tape increment, recorded in the program.
Restoration: uncompute the flip program; SHA-256 digest must match.
```

## Tests

```text
T1  pycosat confirms the multiplier CNF is satisfiable and the factor verifies.
T2  the tape-native WalkSAT finds a factor when it converges; the extracted p*q=N.
T3  uncompute restores the tape bit-exactly after every attempt (success or failure).
T4  the success rate falls / the flips grow with m; the constraint is not planted.
T5  at m=8 the loop is at or beyond the search wall.
```

## Predictions

```text
P1  small m (4) is solvable; m=6..8 is hard.
P2  the flips to success grow with m; failures hit the flip cap.
P3  restoration is exact regardless of success.
P4  the factoring constraint is not the planted SAT of E99; self-seeding is a search.
```

## Falsifier

A constant success/flip profile with m, a failed restoration, or a found factor that
does not multiply to N.
