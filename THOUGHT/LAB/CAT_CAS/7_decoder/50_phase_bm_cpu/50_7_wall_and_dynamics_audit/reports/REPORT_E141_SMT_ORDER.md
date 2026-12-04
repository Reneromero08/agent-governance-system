# E141 - the bit-vector SMT order-finder

**Prereg:** `goals/PREREG_E141_SMT_ORDER.md`
**Code:** `experiments/E141_smt_order.py`
**Run:** `experiments/E141_run.txt`
**Data:** `experiments/E141_smt_order.json`

**Frame:** bridge. CONSTRUCTION INPUTS: `N`, `a`, `w = N.bit_length()`, the
square-and-multiply circuit `pow_bv(a, r, N, w)`, and the minimized exponent `r` in
`[1, N)`. VERIFICATION INPUTS: the solver model `r`, `pow(a,r,N) == 1`, the minimality
over the prime divisors of `r`, the wrong-exponent null, the non-subgroup null, and the
timing.

---

## 1. The candidate

This is outside the smooth-part, fold, and black-box families: a constraint-solving
encoding, not a number-theoretic observable. The congruence `a^r = 1 mod N` is encoded
as a bit-vector circuit of `poly(w)` size:

```text
acc = 1; base = a
for i in 0..w-1:
    acc = r_i ? (acc * base mod N) : acc
    base = base^2 mod N
assert acc == 1
```

The multiplication is widened to `2w` bits and reduced mod `N`, so the circuit is exact
for every `r < N`. The solver minimizes `r`, so the model is the order, not just a
multiple.

## 2. The measurement

```text
N=15     w= 4 true=4      found=4      pow=1 min=1 time=0.01
N=21     w= 5 true=6      found=6      pow=1 min=1 time=0.02
N=35     w= 6 true=12     found=12     pow=1 min=1 time=0.04
N=77     w= 7 true=30     found=30     pow=1 min=1 time=0.05
N=143    w= 8 true=60     found=60     pow=1 min=1 time=0.19
N=255    w= 8 true=8      found=8      pow=1 min=1 time=0.00
N=323    w= 9 true=72     found=72     pow=1 min=1 time=0.54
N=667    w=10 true=308    found=308    pow=1 min=1 time=1.35
N=899    w=10 true=140    found=140    pow=1 min=1 time=1.06
N=1147   w=11 true=180    found=180    pow=1 min=1 time=2.15
N=1763   w=11 true=140    found=140    pow=1 min=1 time=2.77
N=2491   w=12 true=1196   found=1196   pow=1 min=1 time=6.26
N=3599   w=12 true=1740   found=1740   pow=1 min=1 time=9.51
N=5183   w=13 true=315    found=315    pow=1 min=1 time=10.29
N=100003 w=17 true=100002 unknown time=10.00
N=1000003 w=20 true=1000002 unknown time=10.00
N=10000019 w=24 true=1428574 unknown time=10.00
N=100000007 w=27 true=50000003 unknown time=10.00
N=1000000007 w=30 true=500000003 unknown time=10.00
N=4294967291 w=32 true=4294967290 unknown time=10.00
N=2147483647 w=31 true=31 found=31 pow=1 time=0.78
```

Nulls, at N=15, 143, 667:

```text
wrong exponent (r_true + 1)   unsat
non-subgroup target (a^r = c) unsat
```

Checks 6/6:

```text
PASS C1 the solver recovers r for all small cases
PASS C2 pow(a,r,N)==1 and the minimality hold
PASS C3 the wrong exponent is unsat
PASS C4 the non-subgroup target is unsat
PASS C5 the large-order cases are not solved in the budget, and the small-order large-w case is solved
PASS C6 the cost tracks the order, not the bit length
```

## 3. What it means

The circuit is `poly(w)`, but the solver's cost tracks the **order** `r`, not the bit
length. The w=31 case with r=31 solves in 0.78 s; the w=17 case with r=100002 times out.
A large bit length alone is not the difficulty; a large order is.

The nulls are exact: the wrong exponent `r_true+1` and a target outside the subgroup are
both unsat, so the encoding is not trivially satisfiable and the solver is not guessing
a multiple.

The SMT family is therefore a **constraint-solving barrier**, not a `poly(log N)` route.
The encoding size is polynomial, but the search is not. This is the new family the
closed-list enumeration was missing, and it closes the same way: the order's size, not
the input's size, sets the cost.

## 4. The wall

```text
1  the bit-vector circuit is poly(w) and exact for every r < N.
2  the solver recovers r exactly for r <= 1740 (w=4..13).
3  the large-order cases time out at w=17..32; the w=31 r=31 case solves in 0.78 s.
4  the wrong-exponent and non-subgroup nulls are unsat.
5  no jackpot: no poly(log N) order-finding, no RSA break.
```

No jackpot.
