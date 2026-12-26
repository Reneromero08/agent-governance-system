# Why a single projection per site can retain a binary answer

Research-Gate: diagnostic theory and arithmetic certificates. No tuning or promotion.

[Study](REPORT.md) · [Compiler](instrument.py) · [Arithmetic audit](verify20.py) · [Exact sign check](sign20.py)

## What was given, and what was recovered

An atom is a class-character L-function evaluated on a site list. Let $v_i\in\mathbb R^{2k}$ contain its real and imaginary responses at $k$ sites. The public model allows any vector of nonnegative weights summing to one on a specified group of atoms. The mixture law and the form of the question are assumptions. Without such a law no finite cloud determines which interpolations are legal.

The Compass saw shuffled columns with the same column binding across heights. We reused the unmodified [E19 polynomial search](../critical/discover.py) at $1/2+it$, $t=1,\ldots,24$. It grouped columns by a common vanishing equation, $ad-bc=0$ on pairs $(a,b),(c,d)$. The hidden fields determine different lines at a given height, subject to accidental alignments. The [E19 derivation](../critical/LAW.md) gives the relative squared sine $\sin^2(t\log(d_1/d_2)/2)$ for nonzero modes. A common direction does **not** identify the amplitudes. We kept every mode as a distinct candidate vertex.

After grouping, the new measurement grid is $t=104,103,\ldots,25$. The integer audit compared the groups with both the hidden key and every pair on all new sites. If four coordinates have integer centers within one unit, a true zero determinant requires $|ad-bc|\le |a|+|b|+|c|+|d|+2$. The new rows retained precisely the in-field pairs by this necessary test. The analytic identity and field key supply the positive identification.

For each side $A,B$ of a split consider the difference set

$$D_k=\{V_A x - V_B y \mid x\in\Delta^{|A|-1},\ y\in\Delta^{|B|-1}\}
=\operatorname{conv}\{v_i-v_j:i\in A,j\in B\}.$$

The identity follows by taking the product coupling $x_i y_j$ in one direction and the two marginals of any coupling in the other. With all 80 sites the augmented matrix of columns $(1,v_i)$ has full column rank on each panel, as separately certified below. Therefore the difference map on the product of simplices is injective. Equal images would give a zero-sum dependence of these columns. This proves its dimension $|A|+|B|-2$ and its $|A||B|$ vertices. The rectangular relations $(v_i-v_j)+(v_l-v_m)=(v_i-v_m)+(v_l-v_j)$ permit a calculation on two marginal sets instead of enumerating couplings. Shorter projections can identify vertices and change the face structure.

## The entropy comes from the question

For each physically possible transcript $r$ take the set of sides capable of generating it. Define

$$H^*_k=\max_{r\ \mathrm{possible}}\log_2|\{s\in\{A,B\}:r\text{ is possible on side }s\}|.$$

The empty set signals inconsistent premises and never participates in the maximum. No prior on mixtures is assumed. One possible shared reply makes $H^*_k=1$. Disjoint reply sets make $H^*_k=0$. A longer prefix can only decrease the maximum, so bisection can locate the change without inspecting every length. Different prefixes may have different worst-case witnesses. This quantity is neither average prediction loss nor a physical entropy.

In exact arithmetic a shared reply is equivalent to $0\in D_k$. Equivalently there is a nonzero $z$ with

$$\mathbf1^\top z=0,\quad Vz=0,\quad z_A\ge0,\quad z_B\le0.$$

Normalize the positive and negative parts separately to obtain the two rivals. Conversely take their signed difference. **Which signs a dependence can carry** is the invariant. Invertible changes of coordinates at any site leave the exact kernel unchanged. Shared translations cancel by zero total mass. For noisy data a coordinate change must also transport the error set. The dimensions alone cannot identify sign patterns.

## From separation to an instrument

For two disjoint compact convex reply sets there is a linear score separating them strictly. One proof takes the closest point $p$ of their difference set to zero. For every difference $d$ the segment from $p$ to $d$ lies in the set. Minimality implies $p\cdot d\ge\|p\|^2>0$. Split this normal into blocks $w_t=(u_t,v_t)$.

For $K_t=\max(|u_t|,|v_t|)>0$, a local sensor can report

$$m_t=\frac{u_t\Re F_t+v_t\Im F_t}{K_t},\qquad
\mathrm{score}=\sum_t K_t m_t.$$

A zero block can be dropped. The score is identical to the original linear functional. If the full sets intersect, the common reply defeats every deterministic compression. Thus for **one binary convex question** the full reader and an appropriately designed one-scalar-per-site reader have identical exact solvability at each fixed prefix. This also holds with known common additive compact convex uncertainty, absorbed into the two sets. A different question generally changes the normal. The argument says nothing about preserving every answer at once.

The [compiler](instrument.py) uses a linear program to propose a separating direction with a weighted one-norm budget. It fits a threshold between the smallest score on the left and the largest on the right. Each side's extremum is attained at a vertex. Entropy dictates where to stop, and the dual solution gives the actual coefficients. There is no response-conditioned adjustment and no per-packet training. Zero-bit feasibility here is equivalent to robust binary classification. The experiment cannot establish an advantage over an equivalent linear separation algorithm under a different name.

## Precision and independent checks

The actual disk of radius $2^{-32}\max(1,|F_t|)$ depends on the unknown response. We do **not** assume its union over all mixtures is convex. To certify separation we use a common outer box. To certify ambiguity we produce actual admissible pairs. An unresolved gap between bounds would remain unknown.

The same [two expansions and remainder argument](../critical/LAW.md) apply at these new discriminants. Complex ball arithmetic encloses each coordinate to one unit at $S=2^{68}$. We used the Chowla–Selberg series on the full grid and a split-theta integral on three menu heights per panel. They share character weights and the ball library. CatOS checked 64 principal coefficients for each field. For integer column centers $(X_i,Y_i)$ the coordinate radius in integer units is bounded by

$$e=1+\left\lceil\frac{\max(S,\max_i(|X_i|+|Y_i|+2))}{2^{32}}\right\rceil.$$

Convexity gives the bound uniformly in the weights. For a projection with integer coefficients $u,v$, $K=\max(|u|,|v|)$, the uncertainty before final rounding is at most $e(|u|+|v|)/K$. The independent checker works directly on unrounded rational projected centers and allows another full unit for rounding. It checks that the actual fixed threshold lies strictly beyond these worst-case errors from both sides. It also rechecks the three fixed controls and the rotated control. Only the direction search depends on a floating LP.

At each preceding prefix the verified positive rational weights have denominator $2^{51}$. Signed coordinate differences including enclosure errors are below $1/2^{32}$. The midpoint falls inside both allowed complex disks because $\sqrt{2}/2<1$. For a projected tie the largest absolute projection coefficient is one, so we can reach the common scalar midpoint by moving only that coordinate. Equal pre-rounding responses also round identically. For the packet test both coordinates move toward the opposite answer by at most $0.65/2^{32}$ each, including a separate enclosure check. No adversarial sampler substitutes for the uniform inequalities.

## Why exact rivals disappear even while signed solutions persist

Given $n=|A|+|B|$, stack the two side mass equations and $2k$ signed coordinate equations into a matrix $M$ in physical units. Each coefficient can shift by at most $\eta=1/S$. For a dyadic candidate right inverse $B$ the row-sum norm bound

$$d=\|I-MB\|_\infty+n\eta\|B\|_\infty<1$$

proves full row rank of the true matrix by a convergent geometric series. The same calculation on the transpose of the augmented public table proves affine independence. The rank checks use exact integer products after proposing $B$. All 20 winning systems have full row rank and therefore have signed solutions of dimension $n-2-2k$. Deleting coordinate rows preserves row independence.

A retrospective [perturbation check](signs.json) on the frozen preceding-prefix rivals also bounds the correction from a rational mass-two candidate with residual $\rho$ to an exact solution by

$$\frac{\|B\|_\infty(\rho+2\eta)}{1-d}.$$

The largest correction was below $3.83\times10^{-13}$ and the smallest candidate weight exceeded $2.02\times10^{-5}$. Thus all 20 preceding prefixes admit strictly positive exact pairs. At the winning prefixes if $g$ is the stored separating gap, $W$ the larger within-side score range and $\delta=\sum |w_i|$ the center drift allowance, any exact signed fit requires total negative mass at least $(g-2\delta)/(W+2\delta)$. Indeed each side's extreme can move by at most its negative mass times its score range. The smallest certified floor here exceeded $1.89\times10^{-6}$. The sign constraint changes which answers are knowable.

[Nine Lean results](Entropy.lean) check shared-reply implications, linear projection, rotation and shear identities, the rectangle identity, convex bounds and the scalar threshold implication. FormalGen also tested a mutated statement. The analytic expansions, numerical rank witnesses and full separation proof are outside the Lean scope.
