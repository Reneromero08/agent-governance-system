# PREREG E93 - can the conductor-N membership test recover phi(N)?

**Status:** declared before the formal E93 run. Scratch probes fixed the construction;
this run uses a fixed seed and the checks below.

**Frame:** readout, OFF-FRAME. It measures the sample complexity of the only natural
extension of the E92 membership test; it is a wall measurement.

**Claim ceiling:** the conductor-N membership test gives H = ker chi, chi the Jacobi
symbol, and |H| = phi(N)/2. The experiment tests whether counting or sampling H can
recover phi(N) or factor N in poly(log N) time.

## The object

```text
N = p q, conductor-N case: a is a QNR mod p and mod q, order r = phi(N)/2.
H = <a> = {y : gcd(y,N)=1 and chi(y)=1}, chi = Jacobi symbol (., N).
|H| = phi(N)/2.
```

## Tests

```text
T1  H is exactly the Jacobi kernel.
T2  exact phi = N + 1 - (p + q) factors N (sanity).
T3  the sampling estimator phi_hat = 2 N count / m has std ~ N / sqrt(m).
T4  the sample count for error < 1 grows as N^2.
T5  the sum identity S_H = sum_{y in H} y = |H| N / 2 when N = 1 mod 4, and it is
    circular because |H| is the unknown.
```

## Predictions

```text
P1  the membership test is exact: H is the Jacobi kernel.
P2  the estimator std decreases as N/sqrt(m); the slope of log std vs log m is -0.5.
P3  the exact-phi sample count is ~N^2, so log2 m_req grows with slope ~2 in n.
P4  no m <= 1e5 reaches error < 1 for n >= 12; the route is exponential.
```

## Falsifier

A sample size m polynomial in n that recovers phi to error < 1, or a membership test
that disagrees with the Jacobi kernel, or a sum identity that gives |H| without the
count.
