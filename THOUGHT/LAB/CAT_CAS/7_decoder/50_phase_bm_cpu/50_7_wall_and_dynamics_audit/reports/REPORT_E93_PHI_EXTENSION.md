# E93 - the conductor-N membership test cannot recover phi(N)

**Prereg:** `goals/PREREG_E93_PHI_EXTENSION.md`
**Code:** `experiments/E93_phi_extension.py`
**Run:** `experiments/E93_run.txt`
**Data:** `experiments/E93_phi_extension.json`

**Frame:** readout, OFF-FRAME. It measures the sample complexity of the only natural
extension of the E92 membership test; it is a wall measurement.

---

## 1. The question

E92's conductor-N case gives a poly(log N) membership test for
`H = ker chi`, `chi` the Jacobi symbol, `|H| = phi(N)/2`. If `H` could be counted, then
`phi(N)` would follow, and `p + q = N + 1 - phi`, `p - q = sqrt((p+q)^2 - 4N)` would
factor `N`. This probe tests that extension.

```text
exact       sum_{y=1}^{N-1} [gcd(y,N)=1 and chi(y)=1] = phi(N)/2.
sampling    phi_hat = 2 N count / m over m uniform y.
factor      p,q from p+q = N+1-phi and the discriminant.
```

## 2. The run

```text
  n      N     p     q     phi      m_req  log2 m   slope      agree
 10    551    19    29     504      75900   16.21  -0.460        550
 11   1829    31    59    1740     836310   19.67  -0.523       1828
 12   3127    59    53    3016    2444532   21.22  -0.512       3126
 13   7493    59   127    7308   14036262   23.74  -0.520       7492
 14   8453   107    79    8268   17863302   24.09  -0.517       8452
```

Estimator standard deviation for `m = 100, 1000, 10000, 100000`:

```text
n=10  [ 47.27,  15.54,  6.17,  1.88]
n=11  [197.43,  46.29, 19.32,  4.76]
n=12  [357.50,  99.46, 32.73, 10.20]
n=13  [800.95, 197.54, 71.83, 20.73]
n=14  [861.38, 263.84, 68.39, 25.45]
```

Checks 6/6: the membership test is exactly the Jacobi kernel; the exact `phi` factors
`N`; the estimator std scales as `N/sqrt(m)` (slope `-0.46` to `-0.52`); the exact-`phi`
sample count grows as `N^2` (slope `1.97`); the sum identity `S_H = (r/2) N` holds for
`N = 1 mod 4` but is circular; no row reaches std `< 1` at `m <= 1e5` for `n >= 12`.

## 3. What it establishes

```text
1  exact phi requires counting H over N values: O(N) = O(2^n).
2  sampling to absolute error < 1 requires m ~ N^2 = O(2^(2n)); at n=14 that is
   already 1.8e7, and at n=2048 it is 2^4096.
3  the sum S_H = sum_{y in H} y is (r/2) N for N = 1 mod 4, but r = |H| is the
   unknown; the identity is circular.
4  the membership test gives a coset, not the group order. Recovering phi(N) from it
   is exact counting, which is exponential.
```

The conductor-N membership test does not extend to `phi(N)` or to a factor in
poly(log N) time. The exact route is `O(N)`; the statistical route is `O(N^2)`. No
break.
