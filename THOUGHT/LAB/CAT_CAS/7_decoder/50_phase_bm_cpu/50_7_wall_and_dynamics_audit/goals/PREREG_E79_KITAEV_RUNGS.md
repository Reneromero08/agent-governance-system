# PREREG E79 - the iterative/Kitaev multi-rung QPE on the E23 tape

**Status:** declared before the E79 run.

**Claim ceiling:** the O(log N) rung route on the tape, the order and factor, and the
work/Gamma comparison. The oracle is conditional; the tape is the substrate.

## The object

```text
rungs      t = log2 N; k = 2^(t-1-j) for j=0..t-1.
phase      the eigenfrequency phi = c/r; the rung phase k*c/r; the bit c_j.
bit        the majority over R of the cos sign at 2 pi (k c mod r)/r.
x          the t bits; recover_order(n, a, x, t); pow(a,r,N); the factor.
cases      N=65536, a=3 (r=16384); N=65535, a=2 (r=16; 255*257).
tape       the E23 integer tape, phase (k c mod r); bit-exact SHA-256.
```

## Tests

```text
T1  the tape restores bit-exactly after every rung.
T2  the Kitaev bits recover the order at both cases; pow(a,r,N)==1.
T3  the factor gcd(a^(r/2) +- 1, N) is nontrivial.
T4  the work t*R is below E78's T*2^T; Gamma = r/(t*R); the comparison with E75's
    ACZ (work 37952, Gamma 85.3).
```

## Predictions

```text
P1  the O(log N) rungs recover the order and the factor on the bit-exact tape.
P2  the work t*R is far below the O(N log N) FFT (E78) at N=65536.
P3  Gamma = r/(t*R); the N=65536 Gamma is above 1; the N=65535 Gamma is small.
P4  the order route is poly(log N) work, conditional on the phase oracle; the general
    RSA's oracle remains the open piece.
```

## Falsifier

A rung sequence that does not recover the order, a tape that does not restore, or a
factor that fails.
