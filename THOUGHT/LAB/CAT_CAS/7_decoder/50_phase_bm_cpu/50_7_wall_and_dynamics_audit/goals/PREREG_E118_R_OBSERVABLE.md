# PREREG E118 - the exact r-point observable and the CRT failure

**Status:** declared before the formal E118 run.

**Frame:** readout, OFF-FRAME. Measures the observable cost.

**Claim ceiling:** the exact r-point DP p0 matches the dense p0, the CRT per-component
product fails, the dense recovery at r>1e5 stands, and the exact cost is Theta(r). No
claim of a compressed r-free sampler.

## The object

```text
ratio = dp[(-p_q) mod r] / dp[0],  dp over Z/r,
dp_new[k] = dp[k] + (a_j/2) dp[k-p_j] + (conj(a_j)/2) dp[k+p_j],
p0 = (1 + Re(exp(i theta_q) ratio)) / 2.
The CRT hope: dp_r = tensor_i dp_{P_i^e_i}, cost sum_i P_i^e_i. It is false because
T = I + (a/2)S + (conj(a)/2)S^-1 is not the tensor product of the component operators.
```

## Tests

```text
T1  the exact r-point DP p0 matches the dense p0 (max err < 1e-9).
T2  the CRT per-component product fails somewhere (nan or err > 1e-6).
T3  the dense run recovers r>1e5 at w=21,22.
T4  the exact cost is r, not sum_p (r/sum_p > 10 at r>1e5).
T5  the exact DP cost t*r is below 5e7 in-run, and grows with r.
```
