# PREREG E107 - the orbit-basis compression at w>18

**Status:** declared before the formal E107 run.

**Frame:** bridge. CONSTRUCTION INPUTS: `N=2^w-1` (Mersenne), `a=2`, the orbit basis
`{a^j mod N}`, the E39 controlled-U Kitaev circuit in that basis, the E23 tape, no `r`
and no `c`. VERIFICATION INPUTS: the orbit closure, the recovered order, pow, the
factor, the compressed state `2r` vs the full state `2^(w+1)`, the tape digest, and the
compression ratio.

**Claim ceiling:** the exact orbit compression for Mersenne moduli at w=20..40, and the
RSA caveat (`r ~ 2^w` gives no compression).

## The object

```text
The work register is supported on the r orbit elements. In the orbit basis the
controlled-U is a cyclic shift j -> j+k mod r, so the exact state is 2r amplitudes,
not 2^(w+1). For N=2^w-1, r=w (small), so w=20..40 is feasible where the full state
2^(w+1) is not.
```

## Tests

```text
T1  the orbit closes at the true order r.
T2  the orbit-basis Kitaev recovers r for w=20,24,28,32,40.
T3  pow(a,r,N)=1 and the factor follows.
T4  the compressed state 2r fits the tape at every w.
T5  the compression ratio 2^(w+1)/(2r) grows with w.
T6  the tape bits read and the tape restores.
```

## Predictions

```text
P1  the orbit compression is exact and preserves the phase, order, and factor.
P2  w=40 runs where the full state 2^41 is infeasible.
P3  the compression ratio is ~2^w/r; for Mersenne r=w, huge; for RSA r~2^w, ~1.
P4  the tape restores.
```
