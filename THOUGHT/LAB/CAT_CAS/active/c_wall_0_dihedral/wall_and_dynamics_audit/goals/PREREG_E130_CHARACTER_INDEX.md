# PREREG E130 - the induced-character / cycle-index estimator and the phi barrier

**Status:** declared before the formal E130 run.

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

**Claim ceiling:** the cycle count equals phi/r, the induced character at a equals
C=phi/r, the kernel is <a> of size r, the random-element null does not recover r, and
the order needs phi=(p-1)(q-1). No poly(log N) character route.

## The object

```text
G=(Z/N)^*, <a> the subgroup of order r, C=phi/r cosets.
The multiplication-by-a permutation has C cycles of length r.
The induced permutation representation on the cosets has degree C; chi(a)=C.
The kernel of the representation is <a>, size r.
r = phi/C needs phi(N)=(p-1)(q-1).
null: a random element's character gives its own order, not a's.
```

## Tests

```text
T1  the cycle count equals phi/r.
T2  the induced character at a equals C.
T3  the kernel is <a>, size r.
T4  the random-element null does not recover r.
T5  the phi barrier: r=phi/C needs phi=(p-1)(q-1).
T6  the exact pow verification holds.
```
