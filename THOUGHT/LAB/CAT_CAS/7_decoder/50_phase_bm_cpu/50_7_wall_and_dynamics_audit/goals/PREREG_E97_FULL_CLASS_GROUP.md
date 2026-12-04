# PREREG E97 - the full reduced-form class-group enumeration

**Status:** declared before the formal E97 run. Scratch probes validated the congruence
solver against brute force on N=15..91 and fixed the construction; this run uses a fixed
seed and the checks below.

**Frame:** readout, OFF-FRAME. It enumerates the full class group of discriminant -4N;
it is a wall measurement.

**Claim ceiling:** the class number h(-4N), the 2-torsion count, and the isolated
ambiguous form [p,0,q] for n=24..48, and the extrapolation to n=2048. No claim beyond
the enumerated discriminants.

## The object

```text
D = -4N.  A reduced form [a,b,c]: b^2 - 4ac = D, |b| <= a <= c, b >= 0 when |b|=a or
a=c, and gcd(a,b,c)=1.  With b=2B: B^2 = -N mod a, c=(B^2+N)/a.
Enumeration: a = 1..sqrt(4N/3), solve B^2=-N mod each prime power (Tonelli-Shanks +
Hensel, 2-adic lifting), combine by CRT, count reduced primitive forms.
```

## Tests

```text
T1  the enumeration matches brute force on N=15,21,33,35,39,51,55,65,77,91.
T2  the 2-torsion count is 2 or 4.
T3  the first b=0 form is [p,0,q] with p = min(p,q).
T4  h/sqrt(N) is O(1) in [0.3,2].
T5  the class-number exponent, slope of log2(h) vs n for n>=32, is 0.5 +- 0.1.
T6  at n=2048 the enumeration is ~2^1024 forms.
```

## Predictions

```text
P1  h(-4N) = (2 sqrt(N)/pi) L(1,chi), so h ~ sqrt(N) up to the L fluctuation.
P2  the slope is ~0.5; h/sqrt(N) is O(1).
P3  the 2-torsion is 2 or 4; the b=0 form [p,0,q] is an involution and reveals p.
P4  the full class group is O(sqrt N) forms, not poly(log N).
```

## Falsifier

A mismatch with brute force, h not ~sqrt(N), a first b=0 form that is not [p,0,q], a
2-torsion count outside {2,4}, or a slope outside [0.4,0.65].
