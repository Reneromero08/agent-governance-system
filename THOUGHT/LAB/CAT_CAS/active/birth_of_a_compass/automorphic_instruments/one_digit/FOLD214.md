# How much precision does the missing frequency need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh budget214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Supplemental test, after the sparse forecasts

The [original protocol](TRANSFER214.md) stands. The raw forecasts,
matches and fourth roots have been saved. Integration and weight
checks are underway. No direct gas ratios or hidden weight answers
have been used to choose this rule. I have inspected the
predicted correction sizes and the search traces. In this band
$|A_{157}/(W_h-A_{157})|$ ranges from about 0.000124 to 0.000206.
A relative error of one part in a thousand on that term can
therefore be useful at a quarter part per million on the wave.
This test concerns the cost of correcting one site. It retains
the original fits and all public inputs. It does not shorten the
separate menu of final gas products or predict zeros by a product.

### Conditional prediction

At the final site define $w_m=W_h-A_m$. Suppose the actual folded
term is $F$, $|F/A_m-1|\le D_m$, and everything else including
normalization, finite quadrature, rounding and model discrepancy
satisfies $|w_m-T-(F-A_m)|\le \rho |w_m|$ with $\rho=5/10^8$.
Here $T$ denotes the target ratio. Then

$$
b_m=\rho+D_m|A_m/w_m|,\qquad
\frac{|w_m-T|}{|T|}\le\frac{b_m}{1-b_m}\quad (b_m<1).
$$

For each emitted forecast, choose the **first** prime $m$ from
31 to 157 with $b_m/(1-b_m)<1/4000000$. Abstain on failure.
Record every preceding bound. Predict the rule finds a cutoff
below 157 for every emitted forecast, both premises hold, and
the chosen correction passes on both meshes. Expect the same
bound at 31 to be inconclusive, even if the answer happens to
pass. Keep a separate report including the queue extension.
A missing reading cannot earn credit on the original denominator.

### A model for the allowance

Use $z=p^{-s'}$, $s'=2.5+i(100-\Omega)$, $x=|z|=p^{-5/2}$
and $d(w,z)=1-wz+z^2$. Consider a comparison product with real
weights $v$ satisfying $|v_p|\le c_p=p^{1/8}+1$ and estimated
weights $u$ with the same envelope through $m$. This is a
conditional envelope. Assume $|u_p-v_p|\le\delta_p$, one
millionth through 31 and .03 through $m$ beyond that.

* Write $l_p=1-c_px-x^2>0$. For a retained factor the quotient
  of comparison to estimate splits into
  $d(v,x)/d(u,x)$ and $d(u,z)/d(v,z)$. Each differs from 1 by at
  most $\delta_p x/l_p$.
* For an omitted factor use
  $|d(v,x)/d(v,z)-1|\le 2x(c_p+2x)/l_p$.
  Sum over primes through $N=4096$. Above $N$, $l_p\ge1/2$
  and $c_p+2x\le3p^{1/8}$. Sum over all integers by the integral
  bound $12(8/11)N^{-11/8}$.
* Let $S_m$ be the sum of these charges, including the two
  charges per retained prime. Use $D_m=S_m/(1-S_m)$ for $S_m<1$.
  Indeed, if relative deviations are bounded by $e_j$ then the
  total deviation is at most $\prod_j(1+e_j)-1$, bounded by
  $\sum_j e_j/(1-\sum_j e_j)$ by expansion or induction. This
  passes to a convergent limit. Use outward integer bounds for
  the charges. Apply the test to the stored binary numbers.

This estimates how large an error the product could transfer.
It does **not** prove that a finite-grid harmonic equals an
infinite Euler product. Check the actual two premises separately.
No validation by the final small error alone.

### Independent diagnostic after the budgets are committed

Evaluate the fitted odd profile on the finer $h/5$ grid with
the same height cutoff. Write $M_a$ for the odd Mellin sum
including its factor $a$. The finite identity

$$
M_h(s)=\sum_{j=-2}^2 M_{h/5}(s+ij\Omega)
$$

follows from summing fifth roots of unity on each positive
and negative sample. Only multiples of five survive. Use

$$
F=\frac{C(s) M_{h/5}(s-i\Omega)}
        {C(2.5) M_{h/5}(2.5)}
$$

and check the remaining shifts, normalization and fine reading
against the raw wave. Require relative closure below $10^{-9}$.
Compare the two premises and actual errors at all candidate
cutoffs. Keep this expensive diagnostic out of forecast generation.
Neither premise follows from the other. This is a check on the
numerical instrument with no claim of physical observations.

carrier: catalytic_tape
geometry: transfer of error through an attenuated folded component
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh budget214.py --check
hardware dependency: none
