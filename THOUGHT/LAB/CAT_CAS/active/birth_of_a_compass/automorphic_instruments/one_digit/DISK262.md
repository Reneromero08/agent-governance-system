# What transfers from a coarse disk to a finer instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh law262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study 262](STUDY262.md) / [Frozen experiment](PLAN262.md) /
[Earlier conditional theorem](RESOLUTION261.md)

## What a pilot actually proves

Let $F$ denote the unknown normalized finite wave. Let the pilot
fit be $\widehat F$, with Taylor polynomial $T$ of degree 140.
The reference frame, allowed coefficient errors, nuisance gain and
rectangle are those of [Study 260](CONTOUR260.md). The pilot
builds its own disks. A fitted point alone earns no guarantee.

On $|s-z|=R$ lower-bound $|T|$ by the magnitude of its term of
degree $n$ about $z$, less the magnitudes of all the other terms.
Round down, deduct one tick ($10^{-12}$) for truncation and
subtract the charged pilot coefficient error there. A positive
remainder $m$ proves by domination that $T,\widehat F,F$ all have
$n$ zeros counted with multiplicity. Also $|F|\ge m$ on the
circle. The price is uniform over every phase on this circle.

Two concentric such disks of radii $r\le R$ with equal counts
isolate the same zeros $z+a_i$. Divide $F(z+w)$ by
$\prod_i(w-a_i)$. This removes all zeros in the outer disk,
including repeated ones. Apply the maximum principle to the
reciprocal. The remaining factor has modulus at least
$m/(R+r)^n$ everywhere inside. This does not require resolving
even one of the $a_i$. The pair in the challenge yielded
$r=.049152$, $R=.131072$, $m=.033539050928$, and a factor
lower bound of $1.032584306129$.

## A sharp transfer between two analytic functions

Suppose $P$ is a subsequent approximation with $|P-F|\le e<m$
on that outer circle. Put $q=e/m$. The count transfers by
Rouche's theorem. Rescale the disk to unit radius. For each
function $H$ let $B_H$ be the product, repeated by multiplicity,
of $b_a(u)=(u-a)/(1-\bar a u)$ over its zeros there. It has
unit modulus on the boundary. Write $\rho(a,b)=|b_a(b)|$.

Both functions below extend holomorphically over the disk.

$$
G=B_F(1-P/F),\qquad J=B_P(1-(1-q^2)F/P).
$$

Multiplicities cancel the poles. On the boundary $|G|\le q$.
To see why the reverse comparison costs the **same** $q$, let
$x=P/F$. Then

$$
|x-(1-q^2)|^2-q^2|x|^2
=(1-q^2)(|x-1|^2-q^2)\le0.
$$

Hence $|J|\le q$ as well. The maximum principle gives the
same bounds inside. Evaluate $G$ at every zero of $P$ and $J$
at every zero of $F$. A shared zero already has distance zero.
Otherwise the product of distances to the opposite zeros is
at most $q$. Each zero on either side has a neighbor within
$v=q^{1/n}$. A bipartite graph with one or two vertices on
each side and no isolated vertex has a perfect matching.
For two, the two rows either choose different columns or one
row must reach the missing column. Count separate copies of
a multiple zero.

For $d=|a-b|$, the identity

$$
|1-\bar a b|^2=d^2+(1-|a|^2)(1-|b|^2)
\le d^2+(1-d^2/4)^2
$$

follows from the arithmetic mean bound and
$|a|^2+|b|^2\ge d^2/2$. Thus $d/(1+d^2/4)\le v$.
This expression increases up to $d=2$. The matched distance
back in the original coordinates is bounded by

$$
R\frac{2v}{1+\sqrt{1-v^2}}.
$$

For $0<x<2R$, the strict test used in [disk262.py](disk262.py) is

$$
e(4R^2+x^2)^n < m(4Rx)^n.
$$

At $x=2R$ strict inclusion follows from the open disk.
Choose the first passing integer in units of $10^{-9}$ and add
two such units to pay for localization. A returned proxy
must have a verified Taylor disk of radius $10^{-9}$ inside
the quoted circle. Keep the old inner bound if better. When
there is no valid quote, the pilot cannot promise a gain.

**Attainment.** In the unit disk put $h=v/(1+\sqrt{1-v^2})$,
$F=m b_{-h}^n$ and $P=F-qm$. The boundary margin and error
are exact. One new root lies at $h$ across from $n$ copies
of $-h$. This proves sharpness for the stated analytic comparison
with $n=1,2$. It does not prove a minimax bound for arbitrary
estimators, finite prime waves or the full pilot information.

**Where the matching proof stops.** The lists $(0,0)$ and
$(0,1/4)$ have zero one-way nearest distance yet require $1/4$
to match. Even two-way proximity fails for larger groups.
Let $a=1/10$ and

$$
F=(u-a)^2(u+2a),\qquad P=(u+a)^2(u-2a).
$$

On the unit circle take $m=(1-a)^2(1-2a)=.648$ and
$e=4a^3=.004$. Then $q=1/162<(20/101)^3$. The proposed
three-root matching radius would be strictly below $.2$.
Both copies of $a$ have just one eligible partner, $2a$.
A bijection forces one to travel to $-a$. The optimal radius
is $.2$ although the nearest-neighbor distance in each direction
is only $.1$. [Exact checks](law262.json) include the adjacency
matrix and 198 equality cases for the valid orders.

## The mean stays well-conditioned at a double zero

If a boundary comparison is valid the argument principle and
integration by parts give the change in the mean as
$-\oint\log(P/F)\,ds/(2\pi i n)$. The boundary values of
$P/F$ lie in a disk about one excluding zero, so this logarithm
is single-valued in a neighborhood of the contour. Its power
series yields the sufficient radius $R e/[n(m-e)]$.
For a comparison to the fitted pilot itself, $|\widehat F|$
on the boundary was at least $m+e_0$ before subtracting the pilot
error $e_0$. Apply the series to $F/\widehat F$ instead. Its
logarithm has magnitude at most $\log(1+e_0/m)$. Include the
offset of the fitted mean from the chosen center.

A more effective method on the common column multiplies by
a zero-free exponential. Write $w=s-z$ and
$e^{\gamma w}F(z+w)=\sum f_k w^k$. For roots $a,b$ relative
to $z$ in the inner disk,

$$
0=f_1+f_2(a+b)+
\sum_{k\ge3} f_k\sum_{j=0}^{k-1} a^j b^{k-1-j}.
$$

At coincidence the formula is the derivative condition.
Hence the offset of the mean is at most

$$
\frac{|f_1|+\sum_{k\ge3} k|f_k|r^{k-1}}{2|f_2|}.
$$

Require a strictly positive lower bound in the denominator.
Use the untilted fit's quadratic and cubic coefficients
$\hat a_2,\hat a_3$ to propose $\gamma=-\hat a_3/\hat a_2$,
rounded to a complex grid of step $10^{-6}$. This reduces the
cubic if the first two coefficients are small. The bound
never assumes exact cancellation.

For a mode $\exp(-\lambda w)$ set $h=|\gamma-\lambda|$.
The first derivative, second Taylor coefficient and remaining
divided difference have respective error weights
$h$, $h^2/2$, $h(\exp(rh)-1-rh)$ at the center. Sort the
caps afresh by each price, use the joint budget as well, and
charge the independent defect separately. Retain the signed
fitted terms through degree 12 and bound each higher tail by
its fitted amplitude times $h(rh)^{12}\exp(rh)/12!$.
The [result](centroid262.json) is a disk for the true mean
around the reported center. No choice between split branches
or prior knowledge of a double root enters the price.

## A conditional future price

The [exact-iteration estimate](RESOLUTION261.md) bounds
weighted joint error at depth $b$ by
$91\cdot10^9 E_b$, $E_b=9.5\cdot10^{-6}/2^b$. At depth 27
this is below .00720 and $E_{27}<8\cdot10^{-14}$. The
coordinate caps and the joint budget can therefore both be
scaled by $2^{27-b}$ for the ideal model. Fill caps from the
lowest norm under that budget, using the circle's leftmost
real part rounded down to a bin of width $1/256$. Reserve
a tick before rescaling for arbitrary precision approximation.
This extrapolation requires exact product structure and
continuous bounded errors. The archived table defect and the
integer quantizer are never assumed to decrease with depth.

For the challenge this gives sufficient depths 35 and 39
for pair radii .003 and .001. The generic log-ratio rule
would ask for 29 and 31 for the mean. The tilted calculation
already certifies both mean tolerances at depth 27. No
higher-depth data were collected. [The obstruction](FANPROOF262.md)
addresses a different question, what any observer of this
same finite transcript can guarantee.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh law262.py --check
hardware dependency: none
