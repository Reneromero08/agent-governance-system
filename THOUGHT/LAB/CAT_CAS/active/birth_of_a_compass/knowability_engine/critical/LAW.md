# E19 · Phase, relative scale and positivity

Research-Gate: diagnostic theory and one arithmetic check. No tuning or promotion.

[Results](REPORT.md) · [Discovery](discover.py) · [Recurrence](rule.json) · [Integer audit](audit.py) · [Rank and metric](geometry.py)

## What the learner did

An input is an array of ordered pairs of floats indexed by time and anonymous column. Each unordered pair of columns supplies a $24\times15$ matrix with the constant and all linear and quadratic monomials in $(a,b,c,d)$. For column-normalized matrices the routine looks for a single small singular value (at most $10^{-10}$ with the next at least $10^{-9}$). It undoes normalization, rounds the maximum coefficient magnitude to each of $1,2,3$ in turn, checks the remaining coefficients to $10^{-6}$ and checks the resulting integer vector's relative residual to $10^{-10}$. It votes by recurrence across distinct column pairs, then requires complete components.

This bounded search returned a single common polynomial $P=ad-bc$. A general polynomial with bounded integer coefficients could escape this particular numerical search. The output says nothing about uniqueness among all nonlinear descriptions.

For each component pair we take the median of the squared learned polynomial on unit-length inputs. For each sequence separately, a least-squares fit tries affine recurrences with up to three lags, in ascending order, at absolute training tolerance $10^{-10}$. All 21 first fit at two lags. There is no cosine in the fitting code. For example, groups later identified as 1063 and 1151 gave coefficients $(0.003161323,\ 1.993677354,\ -1.0000000000000155)$ for the intercept and last two observations. The learner extrapolated each sequence recursively without incorporating any held-out observations. For each future time it maximized, over reference groups, the smallest predicted contrast with any other group. This is a criterion for isolating a **single** line. It does not optimize separation of mixtures.

## Why the arithmetic admits that equation

Write $d$ for the absolute discriminant and $A_d=\sqrt d/(2\pi)$. Each reduced form $Q$ has determinant-one normalization $2Q/\sqrt d$. In two dimensions the inverse matrix of a symmetric determinant-one form is its integral quarter-turn conjugate. Applying Poisson summation gives $\theta_Q(u)=u^{-1}\theta_Q(1/u)$. Subtraction of two partial zetas cancels the constant terms. Splitting the Mellin integral at 1 leaves the sum of the kernels $u^{s-1}$ and $u^{-s}$ against a real theta difference on $[1,\infty)$. These kernels are conjugate at $s=1/2+it$. Class inversion pairs the conjugate character weights, leaving real coefficients. Thus

$$A_d^s\Gamma(s)L_{d,k}(s)\in\mathbb R,\qquad
L_{d,k}(s)=r_{d,k}(t)\exp[-i(\arg\Gamma(s)+t\log A_d)],\quad r_{d,k}(t)\in\mathbb R.$$

A zero carries no direction. Away from zeros the signed amplitude and the common gamma rotation cancel in the squared observable

$$z_{de}(t)=\frac{P(\Re L_d,\Im L_d,\Re L_e,\Im L_e)^2}
{|L_d|^2|L_e|^2}=\sin^2\!\left(\frac{t}{2}\log(d/e)\right).$$

Equality at one height can be accidental, even between different fields. At $t=0$ every nonzero value is real. At unit-spaced heights the identity implies

$$z(t+1)=1-c+2c\,z(t)-z(t-1),\qquad c=\cos(\log(d/e)).$$

The gamma factor has disappeared. This is why the learned recurrence holds across different characters, even through changes of sign. At zeros the right side gives a continuous geometric prediction even though normalization of the observed value fails. [E10](../line/LAW.md) previously used the known critical-line direction. E19 asks whether a restricted learner rediscovers it and can use it to select measurements.

### What is identifiable

After freezing the learner we interpreted the fitted lag-one coefficient $b$ by $D=\arccos(b/2)$. This uses the unit time step. Above $\pi$ the underlying angular rate aliases. The true panel has $\log(1223/1031)<\pi$, so the distances are $|\log d-\log e|$. A farthest pair fixes endpoints. Distances to either endpoint give a one-dimensional embedding. The maximum disagreement between that embedding and all 21 inferred distances was $4.37\times10^{-13}$ or less. The centered squared-distance matrix $-JD^{{\circ}2}J/2$, $J=I-\mathbf1\mathbf1^T/7$, has one eigenvalue about 0.02203 and six of magnitude below $1.5\times10^{-14}$. This numerical check was retrospective.

Multiplying all $d$ by a common factor or replacing them by $C/d$ leaves all squared contrasts invariant. Such transformations need not preserve the arithmetic catalogue. The contrast alone specifies neither origin nor orientation. Human interpretation supplied the discriminant meaning and the alias range. Absolute field labels came from the grading key. Mixed-field sums generally have no single field direction.

## How the tables were bounded

The [calibrator](source.py) uses the same class cycles as [E18](../fields/calibration.py) and checks the principal counts with CatOS. For each reduced form $(a,b,c)$ let $y=\sqrt d/(2a)$ and $q=e^{-2\pi y}$. The Chowla–Selberg implementation uses the two zeta terms plus the Bessel series for half the Epstein sum. At $\Re s=1/2$ the $k$th divisor sum has modulus at most the number of divisors, bounded by $k$. For $X=2\pi ky$ the integral representation and $\cosh u\ge1+u^2/2$ give $|K_{it}(X)|\le e^{-X}\sqrt{\pi/(2X)}\le e^{-X}$ since $y\ge\sqrt3/2$. The omitted tail from $k$ is bounded by
$$|4\pi^s/\Gamma(s)|\,kq^k/(1-q)^2.$$
The remaining factors have modulus at most one. Complex ball arithmetic includes the remainder before forming each character sum.

The [second expansion](holdout.py) enumerates the lattice counts of each form for the split integral. The enumeration box follows from $Q\ge(ax^2+cy^2)/2$ for reduced forms. At index $n$ a difference of half-counts is bounded by $2n$ since each partial count is at most the total ideal count, bounded prime by prime by the divisor function. Each of the two Mellin kernels on $u\ge1$ has absolute value at most one. Consequently the tail after $N$ is at most
$$\frac{4A_d e^{-(N+1)/A_d}}{(1-e^{-1/A_d})|A_d^s\Gamma(s)|}.$$
Both expansions agree within one unit of $1/S$, $S=2^{68}$, per stored real coordinate at all held-out critical sites. They share the character conventions and ball library. Training converts its enclosed centers to binary64. Forecast errors are observed floating-point discrepancies. The separation proof uses the enclosed integer centers directly.

## Which statement the certificates prove

The supports $P$ and $Q$ in [E18](../fields/LAW.md) have 54 and 31 columns. Each mixture is a nonnegative vector summing to one. A full measurement provides both coordinates with disk radius $2^{-32}\max(1,|F|)$. The projection of the learned polynomial for a fixed reference center $(a,b)$ is $(-b,a)/\max(|a|,|b|)$. This is an implementable design choice made after the polynomial was returned. The reference center is a known integer pair. The device still pays for both coordinates. The linear projection preserves a zero on the reference direction but drops an entire component of the response.

For the stored integer pair $(X_i,Y_i)$ define the conservative error budget in center units

$$e=1+\left\lceil\max(S,\max_i(|X_i|+|Y_i|+2))/2^{32}\right\rceil .$$

Convexity bounds the signal of every nonnegative mixture. A scalar with numerator coefficients of absolute sum $n$ and denominator $k$ has cost $\lceil ne/k\rceil+1$ after rounding. Here $n/k\le2$. For any resulting matrix $R$ and integer separating direction $w$, define
$$g=\min_{i\in P} w^T R_i-\max_{j\in Q} w^T R_j,\qquad
T=\sum_\ell |w_\ell|e_\ell.$$
When $g>2T$ a common transcript is impossible. The midpoint of these two extrema is a decision threshold. [The audit](verified.json) verifies the extrema and also recomputes separation on the unrounded projection. Choosing the candidate vector by linear programming cannot turn a failed check into a proof.

For each earlier prefix, rational weights summing to one on each side give a coordinate discrepancy strictly below $2^{-32}$ including calibration uncertainty. The midpoint fits each complex disk even in two coordinates since $\sqrt2/2<1$. For one scalar, at least one projection coefficient has absolute value one. Its midpoint can be reached by varying only that coordinate. In addition we checked exact collisions by the following argument.

Let $M$ stack the two separate mass constraints and the signed response rows at stored centers, in physical units. Each true entry changes by at most $\eta=3/S$. With $N=85$ columns and a dyadic approximate right inverse $B$ let
$$D=\|I-MB\|_\infty+N\eta\|B\|_\infty.$$
All matrix norms here are row-sum norms. For $D<1$ the true matrix has full row rank by the geometric series. A positive rational candidate $v$ of mass two with residual $\rho$ can be corrected in max norm by at most
$$\|B\|_\infty(\rho+2\eta)/(1-D).$$
Each of 16 checks has that bound below its minimum weight. The claimed dimensions concern pairs of normalized weights. E18 already verified injectivity within each support on its original rows.

### Why the second complex reading is decisive

For 40 and 39 the joint signed system still has rank 64 including the two masses, with defect below $4.01\times10^{-11}$ even under calibration uncertainty. It therefore has a 21-dimensional affine solution space. For an exact signed fit let $\nu$ be the sum of the magnitudes of negative weights across both sides. The minimum left score can decrease by at most the left negative mass times the left score range. The maximum right score can increase by at most the analogous amount. Writing $W$ for the larger stored score range and $\delta=\sum |w_i|$ for the calibration budget in score units gives

$$\nu\ \ge\ \frac{g-2\delta}{W+2\delta}\ >\ 0.00118228.$$

This retrospective [rank and sign check](geometry.json) applies to exact equality. The earlier $g>2T$ proof separately rules out nonnegative rivals with measurement noise. The bound is sufficient and need not be tight. Negative weights are allowed in other scientific models. E19 explicitly inherits the nonnegative premise.

[FormalGen](kernel.json) checked eight Lean implications, including the polynomial identities, the recurrence step and the scalar separation inequality. Poisson summation, the analytic bounds, the floating fitting process and the matrix certificates were checked outside Lean.
