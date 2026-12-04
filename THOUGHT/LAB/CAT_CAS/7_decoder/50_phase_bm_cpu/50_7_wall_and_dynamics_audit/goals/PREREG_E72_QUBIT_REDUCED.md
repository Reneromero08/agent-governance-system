# PREREG E72 - the catalytic-tape phase estimation (the tape is the hardware)

**Status:** declared before the E72 tape run.

**Claim ceiling:** a tape-native phase estimation and its Gamma. The tape is the
substrate; the gate-model qubit count is not the frame.

## The substrate

The E23 catalytic tape: integer phases mod 2^64, borrowed dirty, SHA-256 restoration.
That is the hardware. The E52 gate-model qubit count and the 1.8e6x gap are not the
metric here.

## The object

The 50.14 phase oracle `cos(2 pi k d / N)`, the adaptive cosine zoom, and the tape's
phase cell. The query `k` writes `k*d mod N` to the tape cell, reads it, and uncomputes
it. The answer is read as the cell difference; the tape is restored after every query.

## Tests

```text
T1  the tape's phase read is k*d mod N for every query.
T2  the tape restores bit-identically after every query (SHA-256).
T3  the ACZ recovers d for N = 64, 128, 256.
T4  the native work is the tape operations; the classical path-work is the fixed-point
    scan N/2; Gamma = (N/2) / (3 q) > 1 and grows with N.
T5  the dirty tape's state does not change the answer (catalytic invariance).
T6  the no-query null does not recover d.
```

## Predictions

```text
P1  the tape restores after every query.
P2  the ACZ recovers d at every N.
P3  Gamma > 1 and grows with N; the tape work is the resource.
P4  the gate-model qubit count is not used; the tape is the hardware.
```

## Falsifier

A query whose read is not `k*d mod N`, a tape that does not restore, or an ACZ that
fails on the tape.
