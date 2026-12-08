# PREREG E68 - the arithmetic-to-phase oracle for order finding

**Status:** declared before the E68 physical I/Q tones; the simulated part is
deterministic.

**Claim ceiling:** a concrete test of the arithmetic-to-phase map, the quadrature sign,
and the length scaling. Not a poly(log N) order-finding construction.

## The map

For a base `a` and modulus `N`, the sequence `s_x = a^x mod N` for `x = 0..M-1`; the I/Q
grating

```text
I_x = cos(2 pi s_x / N)
Q_x = sin(2 pi s_x / N)
```

The complex FFT of `I + iQ` has its peak at `j = M/r`; the continued fraction of `j/M`
gives `r`. The builder uses `pow(a, x, N)` only; `r` is not computed classically before
the FFT/CF. The factor follows from `gcd(a^(r/2) +- 1, N)`.

## Tests

```text
S1  simulated map, N = 15, 21, 35, 77; a = 2; M = m r, m = 1, 2, 4, 8;
    the CF recovers r.
S2  the minimum length: M = r recovers; M = r/2 (truncated) fails.
S3  the quadrature: the real-only FFT has +- peaks; the I/Q has one; the sign is read.
S4  the null: a shuffled sequence gives no peak and no r.
S5  the factors from r: gcd(a^(r/2) +- 1, N).
P1  physical I/Q at N = 15, a = 2, r = 4: the FFT peak at 12 kHz; the CF r = 4.
P2  the physical real-only has +- peaks; the I/Q one; the image rejection > 10 dB.
P3  the physical shuffled null has no peak above 10x the median.
```

## Predictions

```text
The map works for M >= r. The length is O(r) = O(N), not O(log N). The quadrature reads
the sign of the peak but does not reduce the length. The poly(log N) order-finding
oracle is not achieved by this map.
```

## Falsifiers

```text
If the CF recovers r for M < r, the length claim fails.
If the physical I/Q or the null fails, the physical map fails.
If the real-only FFT already resolves the sign, the quadrature claim fails.
```
