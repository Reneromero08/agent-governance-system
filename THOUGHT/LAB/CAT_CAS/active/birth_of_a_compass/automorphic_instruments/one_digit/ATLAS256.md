# What two exact magnitude slices identify on the radius-68 disk

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

[Study 256](STUDY256.md) tested a noisy reader at 61. Here we ask what
the underlying finite angular data can determine if measured exactly.

![The boundary at 5p](ATLAS256.png)

**Claim.** With a nonzero anchor at 5, exact centered magnitudes at
two damping settings suffice to recover the ordered weights on all
73 further split directions with $5p\le4624$. On the other 233
directions the same observer can recover the signed difference.
An arbitrary common shift within the weight box is invisible to every
odd angular observation on this disk. If the differences are known,
the missing information for .03 accuracy costs at most 1,414 additional
bits per level. That maximum is attained in the free local model.

There are two distinct hypotheses. The wave inversion below only uses
finitely many real coefficients. Mapping those coefficients to prime
weights requires exact multiplicativity and the local recurrences.
The archived 76 numerical fits are a separate test. These arguments
do not assert their existence as exact automorphic forms or measure
a physical black hole.

## A constructive inversion of two magnitude slices

Let $S$ be the 1,268 distinct norms $a^2+b^2\le68^2$ with $a>b>0$.
Use $L=\min S=5$ and real coefficients $C_n$ with $C_L\ne0$.
Absorb any common complex phase into the gain. Observe

$$
  \log\left|\sum_{n\in S} C_n\,n^{-(\sigma+it)/2}\right|+g_\sigma,
  \qquad \sigma\in\{4,5\}.
$$

Each unknown gain is constant within a slice. Assume all sampled
magnitudes are nonzero, or allow a zero flag and normalize against any
nonzero sample. Take $t=j/2$, $0\le j<K$, with $K=538,959$ distinct
ratios $r=A/B\ge1$ including one. Exponentiating twice the centered
data gives squared magnitudes up to a positive factor. Each is a
linear combination of $\cos(j\log r/4)$, with distinct arguments in
$[0,\log(4624/5)/4]\subset[0,\pi)$. These are degree-$j$ Chebyshev
polynomials evaluated at distinct cosine nodes. The evaluation matrix
is invertible by polynomial interpolation.

Halve the nonconstant coefficients and multiply each by $r^{\sigma/2}$.
Up to a slice-dependent scale, this gives

$$
 B_\sigma(r)=\sum_{A/B=r} C_A C_B B^{-\sigma}.
$$

Write $H$ for the largest nonzero norm. The largest nonzero ratio
$R=H/L$ contains just $C_H C_L/L^\sigma$. Thus the observer can
identify $H$ even with holes in the support. If $H=L$ the normalized
wave is already known. Otherwise divide each slice by its own value
at $R$. Set $x_A=C_A/C_H$, $y_B=C_B/C_L$, hence $x_H=y_L=1$.

Visit the union of $A/L$ and $H/B$ below $R$ in decreasing order,
restricting $A,B$ to $[L,H]\cap S$. For any internal pair at $r=A/B$
we have $A/L>r$ and $H/B>r$. Its normalized contribution
$x_Ay_B(L/B)^\sigma$ is already known. Subtract all such contributions.
Only the endpoint products can remain. Write $t_0=r/R$.
The corrected readings are

$$
  X+t_0^4Y,\quad X+t_0^5Y,\qquad
  X=x_{rL},\quad Y=y_{H/r},
$$

where absent terms are zero. With one unknown, either equation
suffices. With two, divide the difference by
$\delta=t_0^4(1-t_0)>0$ to recover $Y$, then substitute for $X$.
Induction down to $r=1$ recovers every $C_n/C_L$ with its sign.
For unrestricted real waves, one slice can fail even with all times.
At norms 5 and 10 the undamped ratios 8 and 2 give proportional
swapped damped vectors at $\sigma=4$, so their magnitudes agree up
to gain. This example makes no minimality claim inside the narrower
multiplicative model.

**What ran.** [phase256.py](phase256.py) verified [four dense and sparse
grouped examples](phase256.json), including holes and a missing upper
endpoint. With $H=4624$, only 2,515 steps after normalization use
the endpoints. There are 2,496 single steps, 19 double steps and
10,539 interior products to subtract. Four small full time-domain tests
used 4, 4, 24 and 24 readings, with Arb at 1,024 bits. The
1,077,918-site full time-domain count is a sufficient analytical
construction. No dense matrix of that size was inverted. It gives
neither a minimal sample count nor a practical noise tolerance.

## What one double step costs

Treat $X,Y$ as free and suppose the two corrected readings have
independent absolute errors at most $E$. Differencing gives minimax
radius $2E/\delta$ in $Y$. For necessity change $Y$ by $h$ and $X$ by
$-(t_0^4+t_0^5)h/2$. The two exact readings shift by opposite
amounts $\delta h/2$. Their midpoints are compatible with both
worlds when $E\ge\delta h/4$. Taking $h=4E/\delta$ attains the bound.
Thus the .03 condition on **one normalized endpoint** is
$E\le .015\delta$. It is .00046875 at $t_0=1/2$ and about
$2.05\cdot10^{-14}$ at $5/4624$. At the diagonal the two endpoints
also obey a reciprocal relation. This conditioning calculation
describes the uncoupled linear solve. It does not include that
relation, earlier errors, interpolation or other observations.

## From the signed wave to the weights

Take angular order 64. Give each Gaussian prime modulo units an
independent real weight in $[-2,2]$, use $A_0=1$, $A_1=w$,
$A_{j+1}=wA_j-A_{j-1}$ on its powers and multiply on coprime
factors. Sum the odd angular coefficient at each norm, counting one
representative $z$ for each conjugate pair modulo units. Its term is
$\sin(64\arg z)(A_z-A_{\bar z})$. Real axes and diagonals contribute
zero. Use the larger member of the norm-five pair as $a$, the other
as $b$, and write $X=a-b>0$, $S_5=a+b$, $Q=a^2+b^2$. Global
conjugation flips the wave and leaves the magnitudes unchanged, hence
the orientation convention matters.

Let $(c,s)$ be cosine and sine at $2+i$, and $(d,t)$ those at a
chosen $\pi_p$ above $p$, all at order 64. Write $Y_n=C_n/C_5$ and
$u,v$ for the weights at $\pi_p,\bar\pi_p$. Direct enumeration of
norms 25 and 125 gives

$$
 Y_{25}=2cS_5,\qquad Y_{125}-Y_{25}^2/2=(2c^2-1)Q+3-8c^2 .
$$

The second identity follows by taking the two conjugate pairs over
$5^3$. Their coefficients give
$(4c^2-1)(a^2+ab+b^2-2)+(ab+1)$ before subtracting the square.
The constants $c,s,2c^2-1$ are nonzero. Recover $S_5,Q$ then
$X=\sqrt{2Q-S_5^2}$ and the anchor pair. At each further split prime,

$$
 H_p=Y_p=\frac{t}{s}\frac{u-v}{X},\qquad
 Y_{5p}=d(u+v)+cS_5H_p .
$$

The second relation sums the products with $\pi_p$ and its conjugate.
Both $d,t$ are nonzero by exact Gaussian powering on this list.
Solve the first equation for the difference and the second for the
sum whenever the disk contains $5p$. For the log reader the mixed
line is $G=Y_{5p}-Y_{25}H_p=d(u+v)-cS_5H_p$. The opposite sign of
the correction distinguishes the two readers.

For $5p>4624$, each multiple of $p$ present in the disk has multiplier
1, 2 or 4. The integer 3 has no representation by two squares.
The Gaussian prime above 2 equals its conjugate up to a unit.
Each surviving multiplier simply scales the same contrast at angular
orders divisible by four. There is no $p^2$ term and no product
with another split prime. Moving both weights by the same amount
therefore preserves every odd mode, including its sign. This proof
would need revision with a larger disk, an even channel, or external
relations constraining the free weights.

[bridge256.py](bridge256.py) constructs the coefficients by Gaussian
division, then uses exact grouped readings with unequal slice gains.
It recovered all 73 ordered pairs and all 233 differences, with
1,214 nonzero modes. A second world shifted all outer pairs by
$2/25$ and preserved every coefficient. The [record](bridge256.json)
also traces the additional code through decoding, with 1,332 bits
on this example and worst error exactly .03.

## Exact additional alphabet

Given signed difference $D_p$, the mean is in
$[-2+|D_p|/2,2-|D_p|/2]$, of length $w_p=4-|D_p|$.
One message can cover at most .06 of this interval. Thus
$k_p=\max(1,\lceil w_p/.06\rceil)$ symbols suffice by equal bins
with midpoint decoding. For $k_p>1$, the $k_p$ equally spaced
points including endpoints have spacing $w_p/(k_p-1)>.06$.
Their Cartesian product forces the same product of alphabet
sizes. Mixed-radix encoding attains it. At zero differences the
worst case has $67^{233}$ messages, requiring 1,414 bits jointly
or 1,631 if every coordinate gets a separate fixed-width word.
The worst case allows zero flags. It is also possible to avoid
sample zeros by a generic choice of the inner weights. Each sample
is a nonzero polynomial, as its highest degree in $a$ comes solely
from the nonvanishing pure $5^5$ contribution at norm 3,125. A finite
union of such zero sets has empty interior.

## Why the thin spectrum is justified

The two conjugate series contain identical factors for the ramified
prime and each inert prime. Factor these out of their difference
before dividing by the leading norm-five term. In the formal
multiplicative log the common factors add only their own pure powers.
Any reduced numerator containing a fixed prime in a mixed ratio
therefore has zero coefficient. Products are ordered by positive
norm ratios, so truncating after each formal multiplication at
$4624/5$ is exact in the retained range. The least nonconstant
ratio is 2, so powers through nine suffice. [atlas256.py](atlas256.py)
checks factorization in both directions, all 3,288 ratios and eight
independent exact integer trials. It retains 1,621 positions and
removes 1,667. The 154 positions through ratio 64 shrink to 88.
This support bound does not ensure that every retained line is
present, or that a real sampled log equals a finite series.

## Proof boundary

[TwoSlices.lean](TwoSlices.lean) proves 14 local identities,
inequalities and integer checks, including the pivot, balanced
perturbation, mixing identity and bit count. [verify256.py](verify256.py)
uses the two [FormalGen mechanisms](../precision_limits256/) to check
eight rational transitions and replays the evidence. The interpolation,
induction, free-weight interpretation and general packing proof
are given above. They have not been fully mechanized.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify256.py --check
hardware dependency: none
