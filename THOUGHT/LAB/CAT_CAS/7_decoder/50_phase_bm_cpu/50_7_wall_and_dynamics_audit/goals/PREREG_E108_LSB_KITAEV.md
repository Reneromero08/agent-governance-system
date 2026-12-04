# PREREG E108 - the corrected LSB-first Kitaev readout

**Status:** declared before the formal E108 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the E39 controlled-U, the LSB-first rungs
`k=2^(j-1)`, the feedback phase `-2 pi L / 2^(t-j+1)`, the E23 tape, and the orbit basis
for the compression. No `c` is supplied to the source. VERIFICATION INPUTS: the
eigenstate bits, the order, pow, the factor, the tape digest, the state, and the
compression.

**Claim ceiling:** the corrected readout at the E106 source sizes and the Mersenne orbit
compression. No claim of a 2048-bit source.

## The correction

```text
E81/E105/E106: k=2^(t-1-j), no feedback; the outcome is the sign of cos(2 pi k phi),
not the phase bit. E107 exposed it.
E108: for bit b_j, k=2^(j-1) (LSB-first) and theta=-2 pi L / 2^(t-j+1), where L is the
already-measured lower-bit integer. Then cos(2 pi (k phi + theta/2 pi)) = (-1)^b_j.
```

## Tests

```text
T1  the eigenstate bits for N=15, r=4, c=1,2,3 match 1-c/r or c/r.
T2  the full-state source recovers the order at w=17..20 (E106 cases).
T3  the full-state pow and factor follow.
T4  the orbit compression recovers the order at w=20..40 (Mersenne).
T5  the orbit pow/factor follow and the 2r state fits the tape.
T6  every tape restores.
```

## Predictions

```text
P1  the feedback readout is exact on the eigenstate.
P2  the full-state source and the orbit compression recover the orders.
P3  the tapes restore.
P4  the compression state 2r fits where the full 2^(w+1) does not.
```
