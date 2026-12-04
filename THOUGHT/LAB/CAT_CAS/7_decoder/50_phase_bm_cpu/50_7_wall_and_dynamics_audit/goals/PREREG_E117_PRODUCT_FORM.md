# PREREG E117 - the eigenbasis product form and the r-sum observable

**Status:** declared before the formal E117 run.

**Frame:** readout, OFF-FRAME. Measures the compression wall; it resolves the size of
the exact representation and the cost of the observable.

**Claim ceiling:** the product form is exact against the dense state, the r-sum p0 is
exact against the dense p0, the orbit support reaches r, and the r-sum has M > r/4 at
the final step. No claim of a working compressed sampler.

## The object

```text
alpha(c) = prod_{j<q} (1 + (-1)^b_j exp(i theta_j) exp(2 pi i 2^(t-1-j) c / r))
p0 = (1 + Re(exp(i theta_q) sum_c |alpha(c)|^2 exp(2 pi i 2^(t-1-q) c / r))) / 2
M_q = r / gcd(2^(t-q), r)
```

## Tests

```text
T1  the eigenbasis product form is exact (max err < 1e-9).
T2  the r-sum p0 matches the dense p0 (max err < 1e-9).
T3  the orbit support reaches r.
T4  the r-sum has M > r/4 at the final step.
T5  the large case M exceeds w^2 (no poly(w) observable).
```
