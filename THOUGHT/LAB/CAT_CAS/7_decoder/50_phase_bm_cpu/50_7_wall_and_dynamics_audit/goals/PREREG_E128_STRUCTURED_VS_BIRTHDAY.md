# PREREG E128 - the birthday collision vs the structured index-calculus search

**Status:** declared before the formal E128 run.

**Frame:** readout, OFF-FRAME. Resolves the crossover between the two classical routes.

**Claim ceiling:** both routes recover the factor at 24-36 bits; the structured QS is
faster at the largest size; the shuffled null is at chance; the birthday sample count is
L=4 sqrt(r); the structured search is subexponential, not poly(log N).

## The object

```text
birthday: sample L=4 sqrt(r) x in [0,8r); v=a^x mod N; group equal v; gcd distances;
          pow(a,d,N)=1; factor from a^(r/2)+/-1.
QS:       E48 qs_factor: x^2-N smooth over a factor base, GF(2) dependency, gcd.
null:     shuffle the v values.
```

## Tests

```text
T1  the birthday recovers r and the QS factors N at every size.
T2  the structured QS is faster at the largest bit size.
T3  the shuffled-signature null is at chance (<=0.10).
T4  the birthday sample count is L=4 sqrt(r).
T5  the structured search is subexponential (QS time grows; GNFS-2048 2^117 cited).
```
