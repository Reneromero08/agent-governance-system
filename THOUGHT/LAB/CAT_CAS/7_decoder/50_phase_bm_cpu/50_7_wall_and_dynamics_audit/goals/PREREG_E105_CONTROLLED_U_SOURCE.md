# PREREG E105 - the controlled-U phase source with the E104 reconstruction

**Status:** declared before the formal E105 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the E39 controlled-U Kitaev state (work w bits,
ancilla 1, state 2^(w+1)), the rung count t=2w, the E23 tape, the E104 continued
fraction. No r and no c are supplied to the circuit. VERIFICATION INPUTS: the order,
pow(a,r,N), the factor, the tape digest, the state size, and the t=w control.

**Claim ceiling:** the order/factor reconstruction from the controlled-U phase at
w=13..16, and the 2^(w+1) state against the 2^20 tape. No claim of a 2048-bit source.

## The object

```text
The E39 controlled-U: work w bits, ancilla 1, state 2^(w+1), no r and no c.
Kitaev rungs k=2^(t-1-j), j=0..t-1; each rung measures one phase bit of c/r.
E81 used t=w; the CF needs t>2 log2 r, so t=w fails for r>2^(w/2). E105 uses t=2w.
The measured x is the phase c/r; the CF recovers r; the tape holds the bits and restores.
```

## Tests

```text
T1  t=2w recovers the order for N=65536/3, 8192/3, 10403/2, 32768/3.
T2  t=w fails for the large-r cases.
T3  pow(a,r,N)=1; the factor follows for N=10403.
T4  the tape bits read and the tape restores bit-exactly.
T5  the state 2^(w+1) fits the 2^20 tape for w<=19.
T6  the 2048-bit state 2^2049 is 2^2029 times the tape.
```

## Predictions

```text
P1  t=2w passes: the controlled-U source plus the E104 CF recovers the order.
P2  t=w fails for r > 2^(w/2).
P3  the tape restores.
P4  the source works at w<=19; the 2048-bit source is the wall.
```
