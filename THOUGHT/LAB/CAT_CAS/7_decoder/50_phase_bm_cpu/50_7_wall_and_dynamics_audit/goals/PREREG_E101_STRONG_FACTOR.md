# PREREG E101 - the strengthened factoring search at m=4

**Status:** declared before the formal E101 run.

**Frame:** readout, OFF-FRAME. It separates heuristic failure from constraint hardness
on the factoring CNF; it is a wall measurement.

**Claim ceiling:** the success/flip profile of a C WalkSAT with 50 restarts, 20000 flips,
50% noise, and a pycosat baseline, on m=4..8 multiplier CNFs, with a tape replay and
bit-exact restoration. No claim of a general factoring algorithm.

## The object

```text
N = p q, p and q odd m-bit primes.
CNF: bit-vector multiplier p*q=N (same encoding as E100; pycosat validates).
Search: C WalkSAT, 50 restarts, 20000 flips, 50% noise, min-break otherwise.
Baseline: pycosat (CDCL) on the same CNF.
Tape: E23 tape; replay the successful flip sequence, extract p,q, uncompute, digest.
```

## Tests

```text
T1  pycosat solves every CNF and the factor verifies.
T2  the strengthened C search solves m=4 (at least one instance).
T3  the tape replay of the C flip sequence verifies p*q=N and restores bit-exactly.
T4  the success/flip profile is recorded for m=4..8.
T5  if m=4 still fails, the constraint is not the issue (pycosat solves), the heuristic is.
```

## Predictions

```text
P1  pycosat solves all; the constraint is satisfiable and CDCL-easy at these sizes.
P2  the strengthened local search may solve m=4; if it does, the wall moves to m>=5.
P3  if m=4 still fails at 50x the E100 budget, the local-search landscape is the wall.
P4  the tape replay restores regardless.
```

## Falsifier

A found factor that does not multiply to N, a failed restoration, or the C search
solving m=8 (which would move the wall beyond the tested range).
