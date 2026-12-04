# PREREG E78 - the E39 QPE's multi-rung on the E23 tape

**Status:** declared before the E78 run.

**Claim ceiling:** the QPE's multi-rung phase sequence on the tape, the order and factor,
and the work/Gamma comparison. The oracle is conditional; the tape is the substrate.

## The object

```text
phase sequence   a^x mod N for x = 0..2^T-1, on the E23 tape's 2^T cells.
QPE rungs        the FFT at k = 2^j; the peak j; the recover_order(n, a, j, T).
cases            N=8192,16384,32768,65536 (a=3);
                 N=65535 (a=2, the 16-bit 255*257).
```

## Tests

```text
T1  the tape phase sequence restores bit-exactly.
T2  the FFT peak recovers the order at every case; pow(a,r,N)==1.
T3  the factor gcd(a^(r/2) +- 1, N) is nontrivial.
T4  the work T*2^T and Gamma = r/(T*2^T); the comparison with the ACZ (E75: work
    37952, Gamma 85.3) and the gate QPE (E74: state O(N^2)).
```

## Predictions

```text
P1  the QPE's multi-rung recovers the order at every case; the factor follows.
P2  the work is T*2^T (O(N log N)), the Gamma is below 1 at N=65536.
P3  the ACZ's O(log N) work is the fixed-point route; the QPE's O(N log N) is the
    order route. The general poly(log N) total is not reached.
```

## Falsifier

A case whose FFT peak does not recover the order, a factor that fails, or a tape that
does not restore.
