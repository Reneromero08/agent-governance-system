# PREREG E104 - the order-phase re-encoding on the ACZ line

**Status:** declared before the formal E104 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the E23 integer tape, the eigenphase c/r with c
coprime to r, the tape phase oracle, and the ACZ grid. VERIFICATION INPUTS: the recovered
r, pow(a,r,N), the factor, the tape digest, the work, and the controls.

**Claim ceiling:** the order phase c/r is supplied by the experiment (as in E79/E90). The
result is the tape-native reconstruction of r from that eigenphase, not the phase source.

## The three changes from E75/E76/E77

```text
1  the phase is c/r with c random and coprime to r, not 1/r. The 1/r phase is tiny and
   the ACZ cannot start; c/r is O(1) like the 50.14 phase.
2  the read is the full tape phase, so the likelihood uses both cos and sin. The cosine
   alone is even: it locks to 1-u, the orientation alias.
3  the ACZ k range is n^2, not n. The CF needs |u_est - c/r| < 1/(2r^2); k ~ r^2 is the
   QPE precision. k <= n stops at ~1/n and the CF recovers the wrong denominator.
4  the grid refinement keeps a neighborhood around the posterior and re-grids; it does
   not collapse to one grid point at the first round.
```

## Tests

```text
T1  the new zoom recovers u=c/r and the continued fraction gives r.
T2  pow(a,r,N)=1; the factor follows for the semiprime cases.
T3  the tape restores bit-exactly.
T4  the cosine-only control locks to 1-u and the CF gives the wrong r.
T5  the k<=n control fails the CF for the large-r cases.
T6  the work q is bounded; the ACZ is O(q), not the gate QPE.
```

## Predictions

```text
P1  the new encoding recovers r for 65536/3, 65535/2, 8192/3, 10403/2.
P2  the controls fail exactly where E75/E77 failed.
P3  the tape restores.
P4  the phase source c/r remains the conditional input.
```
