# Make the integration window follow the trial parameter

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B moving192.py fit --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [joint experiment](JOINT.md) exposed the cost of searching
twice. Can we keep the full wide search while cutting its work
at low trial parameters? This is a retrospective design on
the 26 original candidates and the [four additions](NEIGHBORS.md).
The prime errors and matches of the six earlier methods are
already known. Those results stay fixed.

## A uniform bound on the discrete tail

The [inverse Mellin fit](../hardening/instruments.py) uses
$s=5/2+it$ on a lattice of step $1/8$. Put $a=7/4$ and
write $G_r(t)$ for the absolute value of the normalized
[gamma factor](../prime_observer.py),

$$G_r(t)=\frac{|\Gamma(a+i(t+r)/2)\Gamma(a+i(t-r)/2)|}
{|\Gamma(a+ir/2)|^2}.$$

The power of $\pi$ has unit magnitude after normalization.
The function is even in $t$. For **any** $r\ge8$, take

$$T=\lceil8r\rceil/8+30.$$

Let $A=\sum_n|c_n|n^{-5/2}$ for the finite Dirichlet series
used by the reader. On every reflection site $|u|\le .08$,
the change in one unweighted real sum from dropping all terms
beyond $T$ and half weighting the two endpoints is less than
$7\times10^{-17} A$ for $A>0$. The comparison can be against
the unbounded lattice or any longer trapezoidal window on
the same lattice. All inequalities here refer to exact arithmetic.

**Gamma estimate.** Set $F_b(x)=|\Gamma(b+ix)|/\Gamma(b)$.
The [gamma product, DLMF 5.8.3](https://dlmf.nist.gov/5.8#E3)
gives $F_b(x)^{-2}=\prod_{k\ge0}(1+x^2/(b+k)^2)$, so $F_b$
increases weakly in $b>0$. In $G_r$ bound each normalized
numerator factor above by $F_2$ and the denominator below by
$F_{3/2}^2$. The [special values](https://dlmf.nist.gov/5.4#E3)
and [recurrence](https://dlmf.nist.gov/5.5#E1) give

$$F_2(x)^2=\pi x(1+x^2)/\sinh(\pi x),\qquad
F_{3/2}(x)^2=4(1/4+x^2)/\cosh(\pi x).$$

For $t=r+30+h$, $h\ge0$, set $v=(t+r)/2$, $w=(t-r)/2$.
Both are at least 15. Using $\cosh x\le e^x$ for $x\ge0$ and
$\sinh x=e^x(1-e^{-2x})/2$ gives

$$G_r(t)\le
\frac{\pi}{2(1-e^{-30\pi})}
\frac{[(v+1)(w+1)]^{3/2}}{1/4+r^2/4}
e^{-\pi(30+h)/2}.$$

The first factor is below 2. At $h=0$ the product of the first
two factors is at most $8[16(r+16)]^{3/2}/r^2$, decreasing
for $r\ge8$ and below 1,000 there. The logarithmic derivative
of the numerator with respect to $h$ is at most
$3(1/24+1/16)/4 < 3/32$. Thus

$$G_r(r+30+h)\le 1000\exp(-15\pi-1.4h)
<4\times10^{-18}\exp(-1.4h).$$

**Summation.** The site factor has magnitude $e^{-2u}<1.2$.
The Dirichlet polynomial has magnitude at most $A$. Charge
both tails, including each changed endpoint at full price.
The resulting multiplier is at most
$2(1.2)(4\times10^{-18})/(1-e^{-1.4/8})<7\times10^{-17}$.
No assumption on the distribution of prime weights enters.

**Conditioning.** If the original nine-vector is $H$, the
change in Euclidean norm of its entries together is bounded
by $\eta=3(7\times10^{-17})A$. When $\|H\|>\eta$, both
directions exist. The two normalized vectors differ by at
most $2\eta/\|H\|$ by adding and subtracting the changed
vector divided by the original norm. The reflection loss is
the squared norm after applying identity plus reversal to the
normalized vector. The operator has norm at most 2, so the
absolute loss change is at most $16\eta/\|H\|$.

This bounds the tail in the discrete model. It gives no global
guarantee of the minimizing parameter, its uniqueness, error
against the continuous integral, accuracy of rounded computations
or sufficiency of the available prime weights. Two close minima
can exchange order. The applied test below checks those risks
numerically on a known panel.

## Test specified before running the new calculation

* Keep the [same packets](t192_public.json), [additions](x192_public.json),
  uniform search from 8 through 194, refinement of all detected
  minima, endpoint searches and local correction. Use $T(r)$
  above for every trial in the **full** search. At the final local
  correction use the original ±224 rule. Do one full search,
  buy no new digits and keep the same nine reflection sites.
  Cache gamma values common to all packets on the coarse grid.
* Compare with the saved mandatory ±224 solution. Count actual
  site-frequency products for all global evaluations, including
  refinements, against the cost of full width at the same trial
  points. Report initial grid costs separately. A change in the
  sites visited by the optimizer can change the total. This cost
  omits polynomial construction, local correction and wave checks.
* Predict at least 35% fewer products on the initial grid, all
  three weights within .01 everywhere, 47 within .003 everywhere,
  all first-three matches at .03 and all fourths within .001.
  Save the new estimates and first triples before any comparison
  in this run. The comparison wave and fourth reference already
  exist or are being computed for the original methods.
  Include every candidate and report deviations at 47 and in
  the spectral parameter against the mandatory wide search.

carrier: catalytic_tape
geometry: discrete Mellin tail as the trial parameter changes
tape-native loop: borrow, restore, vary the width per trial, match three zeros, verify the fourth
repro: python3 -B moving192.py fit --check
hardware dependency: none
