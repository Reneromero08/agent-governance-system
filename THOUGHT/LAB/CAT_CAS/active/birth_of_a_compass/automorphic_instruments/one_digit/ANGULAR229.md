# Eight magnitudes recover three prime weights in a full Gaussian Euler product

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes

**All 144 target weights passed .03 on 48 new lattice products.**
They passed again in each of two targeted noise tests. Feeding only
the first four magnitudes to a model that assumes just three prime
factors produced 90 misses. A separate calculation bounds the
eight-reading estimator's worst error below .027815 for arbitrary
10 ppm errors in the class described below.

![Worst target error on each of the 48 products with four and eight magnitudes](ANGULAR229.png)

### What was decided in advance

* **db90502e** locked the [protocol](ANGULAR_PLAN229.md), estimator,
  generator and [error predictions](budget229.json) after a search
  over spacings, before generating the comparison panel.
* **1e4443b3** locked [384 log readings](readings229.json) and the
  [forecasts](forecast229.json) before grading by local character
  values. The estimator receives magnitudes in order. The public
  commit seed makes this a reproducible procedural separation.
* The [symmetric schedule suggested by Neon](RETURN229.md), the
  adaptive lower bound and the [unknown prime test](IDENTIFY229.md)
  are supplemental. The registered four-site control uses positive
  times $0,T/3,2T/3,T$. It does not use the negative side site.

### A second way to produce the answers

Take the angular local factor in
[De Clerck, Hartnoll and Yang, §5, equations 93–97](https://arxiv.org/pdf/2507.08788#page=22).
At $n=12$ let $z_p(t)=e^{-12i\arg p}|p|^{-6-it}$. Use one
representative of every Gaussian prime up to units, and observe

$$ Y(t)=G\prod_p |1-a_p z_p(t)+z_p(t)^2|^{-1}. $$

The gain $G>0$ is common and unknown. The analysis assumes real
$a_p\in[-2,2]$ throughout. The bound on coefficients is a
Ramanujan assumption for the broader physical application. Here it
holds by construction. It is important that the first six factors
are present even if some of their weights vanish.

To test without feeding local prime weights into the producer, use
[Gaussian Hecke characters](https://arxiv.org/pdf/1705.07498#page=13).
For $4\mid m$ sum

$$ Z_m(s)=\tfrac14\sum_{0\ne w\in\mathbb Z[i]}e^{-im\arg w}|w|^{-s},
\qquad \Re s>2. $$

The factor of four accounts for units. In the ideal norm convention
the exponent is $s/2$. Unique factorization gives an Euler product.
Use both sums in

$$ G\left|Z_{12-\ell}(6+i(t-\tau)) Z_{12+\ell}(6+i(t+\tau))\right|. $$

At each prime the two twists relative to $z_p$ are conjugate.
Multiplying the local denominators gives the exact comparison value

$$ a_p=2\cos(\ell\arg p+\tau\log|p|). $$

The [producer](lattice229.py) sums $w=a+ib$ with $1\le a\le48$,
$0\le b\le48$, one representative per unit orbit. A square shell of
radius $m$ has $2m$ such representatives. The omitted absolute sum
per character is at most $2\sum_{m>48}m^{-5}\le1/(2\cdot48^4)$.
Using 160-bit Arb including this tail and rounding to $10^{-14}$,
each log report is within $3\cdot10^{-7}$ of the exact log.
The [grader](grade229.py) verifies that both 9.5 ppm perturbations
remain within $|Y-Z|\le10^{-5}Z$ for report $Z$. Their signs follow
the inverse row for $2+i$ or its negative. Every stress test refits
from scratch.

These are specific products of two character $L$-functions.
The experiment has yet to test a cuspidal Bianchi eigenfunction
or recover a five-dimensional near-singularity wave.

### Results from the sealed forecasts

| Magnitudes and condition | Within .03 | Peak absolute error, rounded up |
|---|---:|---:|
| 4, three-factor control, clean | 54/144 | .696013 |
| 8, clean | 144/144 | .013129 |
| 8, positive perturbation pattern | 144/144 | .015170 |
| 8, opposite pattern | 144/144 | .011087 |

The [scores](grade229.json) compare the saved decimals to the local
values with absolute enclosure radius $10^{-15}$. A separate
192-bit computation of the same updates from real quadratics
agrees with every saved prediction within $7.23\cdot10^{-13}$.
Each row grades the same 48 products. The two perturbations
stress the estimator on those same products.

### Why eight works

Set $T=2\pi/\log\sqrt5$. Use times $jT/120$ for
$j=0,40,80,120,286,572,858,1144$. The [observer](angular229.py)
fits the first three primes $1+i,2+i,2-i$ together with
$3,3+2i,3-2i$. The latter three absorb interference.
For site-by-prime matrix $z$, write $A=[\mathbf1,\Re z]$.
Take the rows of $(A^\top A)^{-1}A^\top$ after the first as $L$,
so $L\mathbf1=0$ and $L\Re z=I$. For each prime define the vector

$$ R_p(x)=-\log|1-xz_p+z_p^2|-x\Re z_p. $$

Start at zero. For log reports $y$ apply 16 updates

$$ x^{(s+1)}=\operatorname{clip}_{[-2,2]}
  L\left(y-\sum_p R_p(x_p^{(s)})\right). $$

The [bound](budget229.py) splits each weight interval into 128
closed bins. It encloses

$$ E_{ip}\ge\sup_{|x|\le2}\left|L_i
  \Re\left(\frac{z_p}{1-xz_p+z_p^2}-z_p\right)\right|. $$

Apply the row before taking absolute values. A given prime has the
same coefficient at every site. That cancellation also controls the
692 further primes in the square of radius 64. Put $r_p=|p|^{-6}$,
let $S$ be those omitted primes in the square and take

$$ b_i=2\sum_{p\in S}|L_i\Re z_p|+
\|L_i\|_1\left(\frac1{99999}+\sum_{p\in S}\frac{r_p^2}{1-r_p}
+\frac{1}{64^4(1-65^{-6})}\right). $$

These terms cover the omitted fundamentals, log noise, higher powers
and the infinite remainder. For the last term bound each remaining
log contribution by $2r_p/(1-r_p)$ and count every lattice point
modulo units on shells above 64. For the finite three-factor model
only the noise term remains.

The mean value theorem and clipping give a componentwise error bound
starting at $e^{(0)}=2\mathbf1$ and continuing by
$e^{(s+1)}=\min(4\mathbf1,b+Ee^{(s)})$. An independent integer
calculation rounds the entries and each step outward.

| Fitted model | Site indices after 0, 40, 80 | Largest bound on the first three weights |
|---|---|---:|
| Three factors only | 60 | .00936223 |
| Three factors only | 120 | .00203880 |
| Complete product | 120, 71, 142, 213 | .040376575 |
| Complete product | 120, 286, 572, 858, 1144 | .027814147216 |

The final three ceilings in target order are .003408200475,
.027814147216 and .026735453346. These bounds cover the mathematical
estimator under the specified model. The seven-site bound leaves
the .03 question open. Neither the four-site control nor this
seven-site calculation establishes that eight is minimal.

### Reproduction and scope

Use the [Lab environment](REPLAY224.md), Python 3.14, NumPy 2.3.5,
Matplotlib 3.11.2, python-flint 0.9.0 and Lean 4.35.0. Use managed
disk Scratch and run sequentially from this directory.

~~~sh
for job in budget229 lattice229 angular229 grade229 fault229 symmetric229 \
           identify229 verify229 adaptive229 figure229
do
    bash ../compass_cpu.sh "$job.py" --check || exit 1
done
bash ../compass_cpu.sh -m unittest test_229
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

[FormalGen and Lean](verify229.json) checked the scalar return laws,
the pair and update identities and 624 exact comparisons including
all 576 grading decisions. The [adaptive supplement](adaptive229.json)
checks the general derivative numerator, scalar reserve and separation
lemmas and seven further comparisons. The calculus, topological
arguments, harmonic tails and Arb calculations are external to Lean.
The [tests](test_229.py) include an independent prime sieve, a direct
product comparison and targeted controls on gain and hidden factors.

carrier: catalytic_tape
geometry: angular splitting of equal norms, periodic returns and the effect of omitted Gaussian primes
tape-native loop: bound errors, generate lattice readings, seal forecasts, compare local weights, test conditional assumptions
repro: bash ../compass_cpu.sh verify229.py --check
hardware dependency: none
