# PREREG E68b - the arithmetic-to-phase map with the standard order post-processing

**Status:** declared before the E68b tones.

**Claim ceiling:** the same as E68: a concrete test of the map, the quadrature sign, and
the length scaling. Not a poly(log N) order-finding construction.

## What E68 showed

The CF-only recovery takes the top FFT peak's continued-fraction denominator. For
N=35 that denominator is 6 (the true r is 12); for N=77 it is 15 (the true r is 30).
The denominator is `r / gcd(c, r)`, a divisor of r, which is the standard Shor
post-processing situation, not a map failure. E68's physical I/Q at N=15 recovered r=4
at 12 kHz; the real-only FFT had the negative peak; the I/Q image was 9.0 dB.

## The correction

Try the top K peaks' continued-fraction denominators; the first `d` with
`pow(a, d, N) == 1` is r. The map and the data are unchanged. The null uses the
CF-only top peak (the data itself must show the periodicity), not the order check.

## Tests and predictions

```text
S1  simulated N = 15,21,35,77; M = m r, m = 1,2,4,8; the top-K + order check
    recovers r.
S2  M = r/2 (truncated) does not recover r.
S4  the shuffled null's CF-only denominator is not r.
S5  r gives the factors.
P1  physical N=15, a=2: the I/Q peak at 12 kHz; the top-K + order check gives r=4.
P2  the real-only FFT has the negative peak; the I/Q image rejection > 6 dB.
P3  the physical null's CF-only denominator is not 4 and its peak is not 12 kHz.
```

## Falsifiers

```text
Any S1/P1 miss; the truncated length recovering r; the real-only resolving the sign;
the null recovering the true r.
```
