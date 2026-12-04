# PREREG E134 - the ECM / QS / class-group head-to-head at 40-48 bits

**Status:** declared before the formal E134 run.

**Frame:** readout, OFF-FRAME. Compares the direct factor baselines at larger toy N.

**Claim ceiling:** all three methods find a proper factor at 40-48 bits; ECM/QS are
faster than the class group at 48; the class-group slope is ~0.5; the prime null gives
no proper factor; the extrapolations are ECM/QS 2^117 and class group 2^1024. No poly.

## The object

```text
semiprimes at 40, 44, 48 bits, 2 trials each.
ECM: B1=10000, B2=100000, 30 curves (sympy).
QS: E48 qs_factor.
class group: E97 full reduced-form enumeration (O(sqrt N)).
null: a 40-bit prime; no proper factor.
```

## Tests

```text
T1  all three methods find a proper factor at every size.
T2  the exact factors hold (N % f == 0, f in {p,q}).
T3  ECM and QS are faster than the class group at 48 bits.
T4  the class-group slope is 0.5 +- 0.15.
T5  the prime null gives no proper factor.
T6  the extrapolation is not poly.
```
