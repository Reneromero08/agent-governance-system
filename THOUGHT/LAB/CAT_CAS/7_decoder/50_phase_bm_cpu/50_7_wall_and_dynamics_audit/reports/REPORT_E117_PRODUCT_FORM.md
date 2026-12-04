# E117 - the eigenbasis product form and the r-sum observable

**Prereg:** `goals/PREREG_E117_PRODUCT_FORM.md`
**Code:** `experiments/E117_product_form.py`
**Run:** `experiments/E117_run.txt`
**Data:** `experiments/E117_product_form.json`

**Frame:** readout, OFF-FRAME. Measures the compression wall.

---

## 1. The product form

After `q` measurements the E116 work state is exactly a product in the eigenbasis:

```text
alpha(c) = prod_{j<q} (1 + (-1)^b_j exp(i theta_j) exp(2 pi i 2^(t-1-j) c / r))
```

so the state has an `O(q)` parameter description, independent of `2^w`. E117 verifies
this against the dense state (FFT over the orbit) at every step:

```text
N=21     r=6       max prod_err 1.89e-15
N=33     r=10      max prod_err 8.46e-16
N=100003 r=100002  max prod_err 1.24e-15
```

The observable is the `r`-point Fourier sum

```text
p0 = (1 + Re(exp(i theta_q) sum_c |alpha(c)|^2 exp(2 pi i 2^(t-1-q) c / r))) / 2,
```

and it matches the dense `p0` to `4e-15 .. 7e-13`. The state compresses; the observable
does not.

## 2. The run

```text
N=21     r=6       peak_min_basis 4     final_support 6      final_sig 4  final_M 3
N=33     r=10      peak_min_basis 8     final_support 10     final_sig 8  final_M 5
N=100003 r=100002  peak_min_basis 2048  final_support 100002 final_sig 1  final_M 50001
```

Large case, step by step:

```text
q=0   support      2  sig 85646  M 50001
q=5   support     64  sig 16274  M 50001
q=10  support   2048  sig  2842  M 50001
q=15  support  50001  sig   496  M 50001
q=20  support  50001  sig    18  M 50001
q=25  support  50001  sig     2  M 50001
q=30  support  50001  sig     2  M 50001
```

The orbit support grows to `r`. The eigenbasis significant count falls to 1, but the
exact `p0` still needs the `M = r / gcd(2^(t-q), r) = r/2` term Fourier sum, because
`|alpha(c)|^2` has long tails: the Dirichlet tails are polynomial, not exponential, so
truncating the eigenbasis is not exact. The best exact sparse basis, `min(support, sig)`,
peaks at 2048 for `r=100002`, which is 7x `w^2` and `r/49`; it is not `poly(w)`.

Checks 5/5:

```text
PASS C1 the eigenbasis product form is exact (max err < 1e-9)
PASS C2 the r-sum p0 matches the dense p0 (max err < 1e-9)
PASS C3 the orbit support reaches r
PASS C4 the r-sum has M > r/4 at the final step
PASS C5 the large case M exceeds w^2 (no poly(w) observable)
```

## 3. What it means

The compression moves the wall from the state to the observable. The state is `O(q)`
parameters; the measurement is the 0-th Fourier coefficient of a Riesz product

```text
|alpha(c)|^2 = prod_{j<q} (1 + cos(2 pi 2^(t-1-j) c/r + phi_j)),
```

equivalently the subset-sum count of the frequencies `+/- 2^(t-1-j)` modulo `r`. The
exact count has `M = r / gcd(2^(t-q), r)` reachable residues, which is `r/2` for the
large case and `Omega(r)` for RSA-like orders. A `poly(log r)` algorithm would need a
closed form for this Riesz-product coefficient. E118 closes the factor-dependent hope:
the additive DP does not factor over the prime powers (the per-component product
gives nan or a finite wrong value), so the exact cost is Theta(r) even for smooth r.

The one real gain: the best exact sparse basis is not `r` but the crossover
`min(2^q, sig)`, which peaks at 2048 for `r=10^5` (measured) and scales below `r`. That
is an `O(N/49)` memory, not `poly(log N)`, and still impossible at 2048 bits.

## 4. The wall

```text
1  the state is O(q) product form (exact).
2  the observable is an Omega(r) Fourier/subset-sum coefficient (exact).
3  no poly(log N) sampler, no order-finding advantage, no RSA break.
4  the next question: a closed form for the Riesz-product coefficient at powers of 2,
   which is the same factor-dependence E92 recorded for Gauss sums.
```

No jackpot.
