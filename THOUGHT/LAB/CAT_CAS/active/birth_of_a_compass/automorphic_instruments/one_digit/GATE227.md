# When is it safe to subtract interference?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

[Blind experiment](PEEL227.md) · [Wave calculation](WAVES227.md)

**The size of a correction alone cannot establish its value.**
Let $x$ be the original estimate, $y$ the corrected estimate and
$B$ a bound on the corrected error. The corrected estimate beats
the original for *every* target in $[y-B,y+B]$ exactly when

$$|x-y|>2B.$$

The triangle inequality proves sufficiency. If the shift is smaller
or equal, the interval endpoint toward $x$ is a counterexample to
strict improvement. [Lean](PeelLaw.lean) proves the equivalence.
A narrower feasible set can support more decisions. A failed test
means that this one interval cannot settle the comparison.

This diagnostic was devised **after** the registered experiment.
It uses only the readings, the filter and a noise allowance. Applying
it [before consulting the grades](verify227.py) flags 19 clean
improvements on the full grid, six each at 31 and 47 and seven at
127. The shorter prefix gives 24, including all 14 at 79 and 83.
Neither 10 ppm stress test permits any such assertion.
All 43 flagged comparisons agree with the fine table. The zero
count under stress is a useful abstention. Every full-grid estimate
still passes the .03 accuracy test.

## Bound for the corrected observer

Keep the [same model, measurements and weights](SHARED_LOG.md).
For this version require each of 2, 3, 5 and 7 to have a local
factor with reciprocal roots. Let $m$ be 80 or 20, $\sigma=7/5$
and $T$ the allowed error in one **log** reading. For the registered
clean packets take $T=10^{-12}$. For relative error of at most
10 ppm against the report take $T=1/99999$. The stress perturbations
plus the clean reading allowance lie inside that budget.

Let $H$ denote the sixth-power frequency response and
$W_p=\sum_j w_j|\cos(t_j\log p)|$. Only the true grid is even.
Mirroring the reported positive half exactly as in the original
filter is part of the estimator. For $n=q^k\le2p$ and $n\ne p$
take $c_n=2/(k n^{9/7})$. A valid raw bound is

$$B_p=p^\sigma\left(2T W_p +\frac{32}{2^{42}}
+\frac{48}{m^6}+\sum_n c_n H(\log(n/p))\right).$$

There are three refinements over the earlier proof.

* The measurement charge now uses the actual absolute cosine
  weights. For all modes through $2^{168}$, the sum frequency
  $\log(np)$ stays at distance at least $1/2$ from $132\mathbb Z$,
  since $2\le n$, $2\le p\le163$ and $\log(163\cdot2^{168})<122$.
  The same holds for $\log(n/p)$ when $n>2p$, and for $\log p$.
  Thus each such response is at most $m^{-6}$. In the nearby sum
  use the actual nonnegative response instead of a smooth envelope.
* For the four root pairs of the fitted small primes, check
  $q^{7/64}+q^{-7/64}+B_q<q^{1/7}+q^{-1/7}$.
  Hence both fitted roots have modulus at most $q^{1/7}$, including
  the case of real reciprocal roots. The absolute residual
  log coefficient at any prime power is at most $4n^{-5/4}$, using
  $\sigma-1/7>5/4$. Its total mass is at most 16 by integration.
  The unchanged normalization has magnitude at most 8 in logs.
  This gives $2\cdot16+2\cdot8=48$ for remote responses and
  $8\int_{2^{168}}^\infty x^{-5/4}dx=32/2^{42}$ for the far tail.
* For $p>7$ subtract just the higher harmonics of the four recovered
  weights. To bound the remaining nearby terms for $q\le7$, $k\ge2$,
  **replace** $c_{q^k}$ above by
  $k q^{(k-1)/7} B_q/(q^k)^\sigma$. Use the raw bound on the small
  prime because its estimate is frozen before subtraction.

For the last step take true and fitted roots $(a,c)$ and $(b,d)$
with $ac=bd=1$. The power sums at exponent $k$ differ by

$$[(a+c)-(b+d)]\left(\sum_{i=0}^{k-1}a^{k-1-i}b^i\right)
\left(\sum_{j=0}^{k-1}(cd)^j\right).$$

After cancellation a monomial has absolute degree
$|k-1-i-j|+|i-j|\le k-1$. The $k^2$ terms each have modulus
at most $q^{(k-1)/7}$. Divide by $k(q^k)^\sigma$ as required by
the log expansion. This avoids inverse trigonometric functions and
does not assume unit roots. The [five Lean lemmas](PeelLaw.lean)
cover the factorization, degree inequality and interval decision.
The analytic estimates, term summation and connection to the
computed balls remain mathematical arguments outside Lean.

## Numerical and formal checks

The [interval audit](audit227.py) recomputes all 4,256 outputs
(seven forms, 38 weights, four scenarios, four estimators).
It folds the opposite half of the integer convolution and
evaluates the projections with 192-bit real balls. In place of the
observer's complex log factors, it sums individual harmonic
responses through orders 180, 80, 50 and 40 for 2, 3, 5 and 7.
When the fitted weights have magnitude at most 2.5, their roots
have modulus at most 2. With $\rho=2q^{-\sigma}$ the omitted
absolute mass per prime past order $h$ is at most
$2\rho^{h+1}/((h+1)(1-\rho))$. Charge both sidebands.
The difference from every stored estimate is below
$2\cdot10^{-12}$. Allow $10^{-10}$ when making decisions.

| Full grid, worst over 38 primes | Raw upper bound | Corrected upper bound |
|---|---:|---:|
| Clean log error at most $10^{-12}$ | .005183 at 127 | .000342 at 109 |
| 10 ppm | .016409 at 127 | .015922 at 163 |

The earlier [.012458 lower bound](BRACKETS224.md) still applies to
the common real Euler-product class. It includes the four small
local factors. Together these give **.012458 to .015922** for
the best worst-case error on the fixed grid, a ratio below 1.28.
Most of the tightening over .029839 comes from bounding the raw
filter more sharply. The intervention then reduces the 10 ppm
upper bound from .016409 to .015922. It does much more on clean
readings. The minimax statement concerns the mathematical estimator.
The implementation discrepancy was checked on the recorded inputs.

[FormalGen](verify227.json) ran the current Lean kernel on the
five lemmas and 356 reduced integer inequalities. The latter
cover the 266 six-place clean grades, seven improvements, peak
ratio, 43 positive gate comparisons, 38 upper bounds and the
comparison with the prior lower bound. Neither interval-library
correctness nor the numerical reductions are machine-proved.

carrier: catalytic_tape
geometry: a finite difference of reciprocal power sums and a test on the corrected interval
tape-native loop: project, estimate interference, bound the residual, assert improvement only when forced
repro: bash ../compass_cpu.sh verify227.py --check
hardware dependency: none
