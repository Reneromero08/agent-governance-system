# PREREG E133 - the bounded-character smooth part vs p-1 vs ECM

**Status:** declared before the formal E133 run.

**Frame:** readout, OFF-FRAME. A record consolidation across the factor baselines.

**Claim ceiling:** the character smooth part is a divisor of r and a sub-exponent of the
p-1 method; p-1 and ECM find factors directly; the character table is O(N); the shuffled
null is at chance; the exact pow holds. The character route is not poly.

## The object

```text
character smooth part s = lcm of the character orders <=B (a divisor of r).
gcd(a^s-1,N) factors when s covers r_p but not r_q.
p-1: M=lcm(1..B); gcd(a^M-1,N).
ECM: affine Weierstrass, B1=50, 12 curves.
null: a random element's character orders used as the exponent.
```

## Tests

```text
T1  s divides r; the gcd factors or is 1/N.
T2  p-1 finds a factor where the character does (and more).
T3  the ECM finds a factor in every case.
T4  the character table is O(N) (size phi(N)).
T5  the null is at chance (<=0.30).
T6  the exact pow holds.
```
