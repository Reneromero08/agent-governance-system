# PREREG E109 - the QFT-prepared eigenstate and the LSB readout at larger r

**Status:** declared before the formal E109 run.

**Frame:** bridge. CONSTRUCTION INPUTS: the orbit basis of length r, the QFT preparation
`|0> -> FFT -> measure c -> inverse FFT = |u_c>`, the corrected LSB-first Kitaev readout,
the E23 tape. The `c` is measured, not supplied; the orbit length `r` is the known input.
VERIFICATION INPUTS: the prepared phase, the order, pow, the factor, the tape digest, the
state `r` vs `2^(w+1)`, and the r-circularity.

**Claim ceiling:** the QFT-prepared eigenstate at the E106 cases (r=9000..97394) and the
corrected readout. The preparation still needs `r`; that is the recorded wall.

## The object

```text
prepare: |0> -> FFT (uniform over c) -> measure c -> inverse FFT = (1/sqrt r) sum_j
         exp(2 pi i c j / r) |j>.
readout: the corrected LSB-first Kitaev rungs k=2^(j-1) with the feedback phase.
tape:    the bits, restored.
```

## Tests

```text
T1  the prepared phase matches c/r.
T2  the LSB readout recovers the order for r=9000..97394 (where the |1> source failed).
T3  pow(a,r,N)=1; the factor follows for the good bases.
T4  the tape restores.
T5  the orbit state r fits the tape and compresses 2^(w+1).
T6  the preparation measures c but still needs the orbit length r.
```

## Predictions

```text
P1  the QFT preparation is exact; c is measured, not supplied.
P2  the readout recovers the order at the larger r.
P3  the tape restores.
P4  the preparation's r-circularity is the remaining phase-source wall.
```
