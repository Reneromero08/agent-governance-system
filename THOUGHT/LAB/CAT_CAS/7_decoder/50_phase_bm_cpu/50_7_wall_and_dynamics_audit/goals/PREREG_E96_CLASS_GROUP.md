# PREREG E96 - the class-group 2-torsion scaling

**Status:** declared before the formal E96 run. Scratch probes fixed the ambiguous-form
scan; this run uses a fixed seed and the checks below.

**Frame:** readout, OFF-FRAME. It measures the cheapest class-group route, the `b=0`
ambiguous forms of discriminant `-4N`; it is a wall measurement.

**Claim ceiling:** the iteration count of the 2-torsion ambiguous-form search for
n=32,40,48,56, and the extrapolation to n=2048. The full class group is at least as
expensive; this probe does not need to enumerate it.

## The object

```text
D = -4N.  A form [a,b,c] has b^2 - 4ac = D.
The ambiguous forms of order dividing 2 include the b=0 forms [a,0,N/a] for a | N.
The principal form is [1,0,N]; the nontrivial 2-torsion is [p,0,q].
Scanning a = 1..sqrt(N) for a | N is the 2-torsion search.
```

## Tests

```text
T1  the scan finds the smaller factor p.
T2  [p,0,q] has discriminant -4N and is an involution (b=0, ac=N).
T3  the iteration count is min(p,q).
T4  the slope of log2(iterations) vs n is 0.5 +- 0.05.
T5  at n=2048 the scan is ~2^1024 iterations.
T6  the iteration count is exponential, not poly(log N).
```

## Predictions

```text
P1  the 2-torsion is found at a = min(p,q) ~ 2^(n/2), after O(sqrt N) iterations.
P2  the slope is 0.5; at n=2048 the scan is 2^1024 iterations, ~10^290 years at
    1e9 iterations/s.
P3  the full class group (all reduced forms) has ~sqrt(N) L(1,chi) elements, at least
    as expensive as the 2-torsion search.
```

## Falsifier

A poly(log N) iteration count, a scan that misses the factor, a form that is not an
involution, or a slope outside [0.45,0.55].
