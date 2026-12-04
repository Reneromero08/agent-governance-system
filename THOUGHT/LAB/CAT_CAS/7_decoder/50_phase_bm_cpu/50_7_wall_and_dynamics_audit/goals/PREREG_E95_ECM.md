# PREREG E95 - the ECM curve-count scaling

**Status:** declared before the formal E95 run. Scratch probes fixed the parameters
(`B1=10000`, `B2=100000`) and the K grid; this run uses a fixed seed.

**Frame:** readout, OFF-FRAME. It calibrates the elliptic-curve method's curve count
against factor size; it is a wall measurement.

**Claim ceiling:** the smallest `max_curve` that factors a balanced semiprime with
b-bit factors at b=40,48,56,64, and the standard asymptotic extrapolation to b=1024.

## The object

```text
N = p q, p and q b-bit primes, p,q > 1e5.
ECM: B1 = 10000, B2 = 100000, max_curve K in {10, 50, 200, 800}.
Kmin = the smallest K that returns {p,q}.
```

## Tests

```text
T1  b=40,48 factor at K <= 200.
T2  b=64 needs K > 50 in at least one trial.
T3  the maximum Kmin is nondecreasing in b.
T4  the ECM asymptotic at b=1024, exp(sqrt(2 ln p ln ln p)), exceeds 1e40.
T5  the b=64 Kmin exceeds the b=40 Kmin.
```

## Predictions

```text
P1  small factors (40-48 bits) fall in the first few curves.
P2  the curve count grows with b; 56-64 bit factors need tens to hundreds of curves.
P3  at b=1024 the asymptotic cost is ~10^42 curve operations, not poly(log N).
```

## Falsifier

64-bit factors found at K<=10, or 40-bit factors needing >200, or the 1024-bit
asymptotic below 1e40.
