# PREREG E110 - the sine bit readout on the eigenstate and the |1> source

**Status:** declared before the formal E110 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the QFT-prepared eigenstate (r known), the |1>
full source (2^(w+1), no r), the sine bit observable at k=2^j, the E23 tape.
VERIFICATION INPUTS: the eigenstate bits, the order, the |1> failure, the tape digest,
the state and compression.

**Claim ceiling:** the sine bit readout on the eigenstate and the |1> source at
w=17..19. The r-circularity is tested, not assumed.

## The object

```text
The phase bit [2^j c/r > 1/2] is the sign of sin(2 pi 2^j c/r), not cos. The sine test
applies -i to the ancilla before the final H.
On a known eigenstate the bits are exact. On |1> = sum_c |u_c>/sqrt(r), the sequential
measurements do not pin a single c.
```

## Tests

```text
T1  the sine bits match the eigenstate phase.
T2  the sine readout recovers the order on the eigenstate.
T3  the |1> source still fails (the r-circularity is not broken).
T4  the tape restores.
T5  the eigenstate 2r fits and compresses 2^(w+1).
```

## Predictions

```text
P1  the sine bits are the correct phase bits on the eigenstate.
P2  the |1> source fails; the r-circularity remains.
P3  the tape restores.
```
