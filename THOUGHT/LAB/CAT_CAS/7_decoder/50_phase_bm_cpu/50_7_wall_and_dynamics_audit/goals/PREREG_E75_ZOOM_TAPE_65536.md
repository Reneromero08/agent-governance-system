# PREREG E75 - the E64 zoom grid on the tape at N=65536; the order phase route

**Status:** declared before the E75 run.

**Claim ceiling:** the zoom-grid work and Gamma on the integer tape, and the same phase
route for an order. The oracle is conditional; the tape is the substrate.

## The object

```text
ACZ zoom    the E64 zoom grid (B=256, Q=32, 99.9% interval, local 81) on the E23
            integer tape; N=65536, d=32767; phase k*d mod N; bit-exact.
order zoom  the same grid on the tape phase k/r for a=3, N=65536; the order r is
            encoded in the tape phase; the grid recovers r.
```

## Tests

```text
T1  the ACZ zoom tape restores bit-exactly after every query.
T2  the ACZ zoom recovers d=32767; the query count and Gamma.
T3  the order zoom tape restores bit-exactly; recovers r; the query count and Gamma.
T4  the work: the zoom grid ~B*Q*levels + local; the exact posterior O(N); the gate
    QPE state O(N^2). The zoom work is the poly(log N) route with constants.
T5  the comparison at N=65536: exact posterior work 2.6e5, Gamma 2730.7 (E74);
    zoom work ~1.4e5, Gamma ~20; gate QPE state 6.7e7 (N=8192).
```

## Predictions

```text
P1  the zoom grid recovers d and r on the tape; the tape is bit-exact.
P2  the zoom work is ~1.4e5, below the O(N) exact posterior at N=65536, and the
    gap grows with N.
P3  the zoom Gamma is lower (~20) because it uses ~500 queries instead of 3-4; the
    work/Gamma trade is explicit.
P4  the order phase route is the same tape; the oracle is conditional on the phase
    source, not a classical order computation.
```

## Falsifier

A zoom run that does not recover, does not restore bit-exactly, or whose work does not
beat the O(N) posterior at the same N.
