# PREREG E106 - the controlled-U source at w=19-20 and the exact tape cutoff

**Status:** declared before the formal E106 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the E39 controlled-U Kitaev state (work w bits,
ancilla 1, state 2^(w+1)), t=2w rungs, the E23 tape (2^20 cells of 8 bytes), no r and no
c. VERIFICATION INPUTS: the order, pow, the factor, the tape digest, the state bytes,
and the two cutoff encodings.

**Claim ceiling:** the order/factor/restoration at w=17..20 and the exact state cutoff.
No claim of a tape-native compression; that is the next test.

## The object

```text
state = 2^(w+1) complex128 amplitudes (16 bytes each).
tape = 2^20 cells of 8 bytes = 8 MB.
cutoff A (amplitude count): 2^(w+1) <= 2^20  => w <= 19.
cutoff B (complex bytes):   2^(w+1) * 16 <= 2^20 * 8 => w <= 18.
```

## Tests

```text
T1  the order is recovered for w=17..20.
T2  pow(a,r,N)=1; the factor follows for the semiprimes.
T3  the tape bits read and the tape restores bit-exactly.
T4  the complex-state cutoff is w=18; w=19 exceeds the tape bytes.
T5  the amplitude-count cutoff is w=19; w=20 exceeds the cells.
T6  the 2048-bit state 2^2049 is 2^2029 times the tape.
```

## Predictions

```text
P1  the controlled-U source works to w=20 in RAM.
P2  the exact tape cutoff is w=18 for complex amplitudes, w=19 for amplitude counts.
P3  the tape restores.
P4  the 2048-bit source remains the wall.
```
