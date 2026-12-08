# E97 - the full reduced-form class-group enumeration

**Prereg:** `goals/PREREG_E97_FULL_CLASS_GROUP.md`
**Code:** `experiments/E97_full_class_group.py`
**Run:** `experiments/E97_run.txt`
**Data:** `experiments/E97_full_class_group.json`

**Frame:** readout, OFF-FRAME. It enumerates the full class group of discriminant `-4N`;
it is a wall measurement.

---

## 1. The method

```text
D = -4N.  A reduced form [a,b,c]: b^2 - 4ac = D, |b| <= a <= c, b >= 0 when |b|=a or
a=c, and gcd(a,b,c)=1.  With b=2B: B^2 = -N mod a, c=(B^2+N)/a.

for a = 1..sqrt(4N/3):
    solve B^2 = -N mod a:
        prime powers via Tonelli-Shanks (odd) and bit lifting (2-adic),
        then CRT;
    each root B in [-a/2,a/2] gives c; count the reduced primitive forms.
```

The count is the class number `h(D)`; the ambiguous forms (`b=0`, `|b|=a`, `a=c`) are
the 2-torsion. The `b=0` form `[p,0,q]` reveals the factor.

## 2. Validation and run

```text
brute-force match: N = 15,21,33,35,39,51,55,65,77,91  (10/10)

n=24 N=8543669          p=3389     q=2521     h=4432     amb=4 first=2521     1.516  0.01s
n=28 N=173543827        p=11863    q=14629    h=4716     amb=2 first=11863    0.358  0.02s
n=32 N=3341715151       p=51767    q=64553    h=37150    amb=2 first=51767    0.643  0.23s
n=36 N=42259671257      p=184057   q=229601   h=173408   amb=4 first=184057   0.844  0.63s
n=40 N=559560203791     p=605191   q=924601   h=499674   amb=2 first=605191   0.668  3.22s
n=44 N=12951653572901   p=3126533  q=4142497  h=5304340  amb=4 first=3126533  1.474 16.97s
n=48 N=234404575025329  p=15675307 q=14953747 h=6921876  amb=4 first=14953747 0.452 36.42s

class-number slope log2(h) vs n (n>=32) = 0.5005
at n=2048: 2^1024 forms, 5.70e+291 years at 1e9 forms/s
```

Checks 6/6: the brute-force match; the 2-torsion count is 2 or 4; the first `b=0` form
is `[p,0,q]` with `p=min(p,q)`; `h/sqrt(N)` is O(1) in [0.3,2]; the class-number slope
is 0.5005; the 2048-bit enumeration is `2^1024` forms.

## 3. What it establishes

```text
1  the full class group is h(-4N) ~ sqrt(N) L(1,chi); h/sqrt(N) is O(1).
2  the measured exponent is 0.5005, the sqrt(N) law.
3  the 2-torsion is 2 or 4; the b=0 form [p,0,q] is an involution and factors N.
4  the factor is found at a = min(p,q) ~ 2^(n/2); the full enumeration is O(sqrt N)
   forms, not poly(log N).
5  at n=2048 the enumeration is 2^1024 forms, ~5.7e291 years at 1e9 forms/s.
```

The full class group and its 2-torsion factor `N`, but only in `O(sqrt N)` time. No
break.
