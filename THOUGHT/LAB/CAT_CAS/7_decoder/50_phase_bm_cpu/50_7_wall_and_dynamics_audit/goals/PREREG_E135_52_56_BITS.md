# PREREG E135 - the ECM/QS head-to-head at 52-56 bits and the scaling verdict

**Status:** declared before the formal E135 run.

**Frame:** readout, OFF-FRAME. Extends the factor baseline comparison.

**Claim ceiling:** ECM and QS find the exact factors at 52 and 56 bits; the 56-bit prime
null gives no factor; the combined 40-56 bit QS slope is <1 (subexponential, not poly);
the class group is capped and its measured 0.556 slope cited; the 2048-bit
extrapolations are ECM/QS 2^117 and class group 2^1024.

## The object

```text
semiprimes at 52, 56 bits, 2 trials each.
ECM: B1=10000, B2=100000, 60 curves (sympy).
QS: E48 qs_factor.
class group: capped; E134 slope 0.556; 52/56 extrapolation 240/960 s.
null: a 56-bit prime; no proper factor.
```

## Tests

```text
T1  ECM and QS find the exact factors at 52 and 56 bits.
T2  the 56-bit prime null gives no proper factor.
T3  the combined QS slope is <1 (subexponential, not poly).
T4  the class-group slope 0.556 is cited and the run capped.
T5  the exact factors hold.
T6  the 2048-bit extrapolation is not poly.
```
