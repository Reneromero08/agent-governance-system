# E132 - the bounded-order character barrier

**Prereg:** `goals/PREREG_E132_BOUNDED_CHARACTER.md`
**Code:** `experiments/E132_bounded_character.py`
**Run:** `experiments/E132_run.txt`
**Data:** `experiments/E132_bounded_character.json`

**Frame:** readout, OFF-FRAME. A new group-algebra observable.

---

## 1. The observable

A character of fixed order `k` (quartic, cubic, ...) is poly-computable via reciprocity;
its order divides `k`, so it constrains only the `k`-part of `r`. The lcm of all
character orders `<= B` covers only the `B`-bounded part of `r`: the product over
primes `p <= B` of the largest `p^e <= B` that divides `r`.

## 2. The run

`p = 7` (`r_p = 3`), `q` with 2 a primitive root and a prime factor `> B` in `q-1`,
`B = 12`:

```text
N=371 q=53  r=156 full=156 small(12)=12 bounded=12 cofactor=13 pow(small)=False pow(r)=True null=0.10
N=413 q=59  r=174 full=174 small(12)=6  bounded=6  cofactor=29 pow(small)=False pow(r)=True null=0.05
N=581 q=83  r=246 full=246 small(12)=6  bounded=6  cofactor=41 pow(small)=False pow(r)=True null=0.00
N=749 q=107 r=318 full=318 small(12)=6  bounded=6  cofactor=53 pow(small)=False pow(r)=True null=0.00
```

Checks 6/6:

```text
PASS C1 the full character-table lcm equals r
PASS C2 the order<=B lcm equals the B-bounded part of r
PASS C3 the cofactor is >1 and pow(a,small,N)!=1
PASS C4 the exact pow holds for the full r
PASS C5 the bounded-order characters miss the large cofactor
PASS C6 the random-element null is not a signal (<=0.60)
```

The full-table lcm is exact. The order-`<=B` characters give the `12`-bounded part (12 or
6); the large cofactors `13, 29, 41, 53` are outside. `pow(a,small,N) != 1`, and the
exact `pow(a,r,N)=1` holds.

## 3. The barrier

The fixed-order Jacobi/quartic/cubic symbols are poly-computable via reciprocity, but
their order divides the fixed `k`, so they cover only the `B`-bounded part of `r`. The
large cofactor needs a character of order `Omega(r)`, whose reciprocity modulus grows
with the order; that is not `poly(log N)`.

This sharpens the E131 character-table barrier: the table's *large-order* part is the
inaccessible part, and it is exactly the part that carries the large factor of `r`.

## 4. The next route

The ECM/class-group baseline (E95/E96/E97): ECM is subexponential in the factor size,
the class group is `O(sqrt N)` (measured slope 0.5005 in E97). These are the measured
baselines for finding the large factor directly, without the character table.

## 5. The wall

```text
1  the full character lcm equals r.
2  the fixed-order characters give only the B-bounded part.
3  the large cofactor needs an order-Omega(r) character, not poly.
4  the next route is ECM/class group (E95/E96/E97), subexponential/sqrt.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
