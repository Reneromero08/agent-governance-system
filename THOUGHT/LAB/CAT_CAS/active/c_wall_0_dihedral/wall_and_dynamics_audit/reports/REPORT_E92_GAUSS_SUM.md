# E92 - the direct Gauss-sum structure probe

**Prereg:** `goals/PREREG_E92_GAUSS_SUM.md`
**Code:** `experiments/E92_gauss_sum.py`
**Run:** `experiments/E92_run.txt`
**Data:** `experiments/E92_gauss_sum.json`

**Frame:** readout, OFF-FRAME. It measures the additive Gauss sums of the orbit; it is a
wall measurement, not a forward bridge.

---

## 1. The object

```text
H = <a> mod N, order r.
G(k) = sum_{y in H} exp(2 pi i k y / N), k = 0..N-1.
d = phi(N)/r, the index of H in (Z/N)^*.
```

The direct route asks whether `G(k)` has a short recurrence, a flat closed form, or a
unit part that recovers `H` without the factor.

## 2. The run

```text
  n      N      r   d  cond   |G|min   |G|max  unitvals     corr   supp nonunit
 10    899    420   2     q    2.828  420.000         2  -0.1713      0       3
 11   1739    828   2     q    3.464  828.000         2  -0.1555      0       3
 12   3953   1914   2     N   29.000 1914.000         2   0.9847   1914       2
 13   7571   3696   2     N   33.000 3696.000         2  -0.9882   3696       2
 14  14017   6890   2     p    5.196 6890.000         2  -0.0854     53       3
```

The unit values:

```text
  n=10: 0.500 - 2.784i (420), 0.500 + 2.784i (420); conductor q=31;  diff^2=31
  n=11: 0.500 - 3.428i (828), 0.500 + 3.428i (828); conductor q=47;  diff^2=47
  n=12: -30.936 (1914), 31.936 (1914);              conductor N=3953; diff^2=3953
  n=13: 0.500 - 43.506i (3696), 0.500 + 43.506i (3696); conductor N=7571; diff^2=7571
  n=14: 0.500 - 5.172i (6890), 0.500 + 5.172i (6890); conductor p=107;  diff^2=107
```

Checks 7/7: Parseval, no zeros, multiplicative invariance, `d` unit values, the period
difference `sqrt(c)` with `c` in `{p,q,N}`, the unit-only dichotomy, the non-unit sums.

## 3. The dichotomy

The unit part of the additive Gauss sums has exactly `d = phi(N)/r` values, the Gaussian
periods

```text
eta_0 = (mu(N) + tau)/2,   eta_1 = (mu(N) - tau)/2,   tau^2 = c,
```

where `c` is the conductor of the quadratic character with kernel `H`.

```text
c = N    the values are computable from N (Jacobi symbol and the quadratic Gauss sum
         sign). The unit-only inverse recovers H's membership up to the known complement
         fixed by N mod 4: support = r, |corr| > 0.98. But r = |H| = phi(N)/2, and
         phi(N) is not computable from N without factoring.

c = p or q   the values require the factor. The unit-only inverse fails: |corr| < 0.2,
             support 0 or 53, not r.
```

The non-unit sums `G(k)` for `gcd(k,N)>1` carry the factor information and are not in
the unit set; computing them needs the orbit or the factor. No zeros: `min |G| > 0`, so
there is no short additive recurrence, and the shift-register linear complexity over C
is `N`.

## 4. What it establishes

```text
1  the additive Gauss sums are nonzero everywhere; no additive recurrence.
2  the only compression is multiplicative: d unit values, the Gaussian periods.
3  the compression is computable from N only when the conductor is N; for conductor
   p or q it requires the factor.
4  even in the conductor-N case, the compression gives membership in H, not the group
   order r = phi(N)/2; phi(N) still requires factoring.
5  the non-unit sums carry the factors and require the orbit.
```

The direct Gauss-sum route does not bypass the factorization. It either needs the
factor (conductor `p` or `q`), or it gives a membership test whose group order is still
`phi(N)/2` (conductor `N`), or it needs the orbit for the non-unit sums.

No break.
