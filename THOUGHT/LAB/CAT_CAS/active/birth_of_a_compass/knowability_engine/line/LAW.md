# Exact interpolation on the critical line by positive mixtures

Research-Gate: diagnostic mathematical argument with an independent finite example. No optimization or priority claim.

[Worked example](REPORT.md) · [Measurement contract](PLAN.md) · [Formal scope](PhaseLine.lean) · [Contrast with E9](../mirror/LAW.md)

## Result and quantifiers

Use the ordinary ideal-class series $L_d(s,\chi)$ of imaginary quadratic maximal orders of fundamental discriminant $-d$. We may restrict to characters with $\chi^2\ne1$. Such characters give cuspidal weight-one forms. We use real positive weights summing to one, independent of the point s. Discard zero weights and fold inverse characters. Neither a field bound nor a mode count is given.

Let $t_1,\ldots,t_k$ be **any finite list of distinct positive real heights**. Fix any $c>0$, any $z_1,\ldots,z_k\in\mathbb C$ and any finite coefficient cutoff N. Write $s_j=1/2+it_j$.

**Two-field interpolation.** There exist two distinct fields of arbitrarily large discriminant magnitude, each contributing half the mass of a finite positive mixture F, such that

$$ F(1/2)=c,\qquad F(s_j)=z_j,\qquad
 a_F(n)=\mathbf 1_{\{n\text{ is a square}\}}\quad(1\le n\le N). $$

**One field.** For the same c and N with all $z_j=0$, a normalized mixture at a single arbitrarily large field can also realize the entire packet. More generally the field can realize any bounded real coordinates on its own phase lines in the construction below.

This is a claim about sums of genuine infinite series. No assertion is made that each such sum is itself an Euler product or a single eigenform. The fields can grow extremely rapidly with the data. The proof below is a mathematical derivation. The [Lean receipt](kernel.json) covers some algebra and the adaptive decision implication. It does not check the analytic construction.

### Consequences for the Engine

1. Given any single-field source with positive central value, even a single character, **any finite list of its critical values alone** can be imitated exactly by an entirely foreign mixture. Take N = 1. Negative heights give conjugate data. This applies to an adaptive exact algorithm on the finite path it actually takes on that source, even when it knows the proposed field.
2. If the field is unknown, a deterministic observer with a uniform finite query budget cannot decide whether all mass comes from one field, even if it can also request individual Dirichlet coefficients at arbitrary indices. Answer 1 at the center, zero at every other height and the square indicator for coefficient queries. On termination use the largest queried index as N. Both worlds realize that path exactly. The fictitious oracle need only be realizable on each finite path. A budget valid on all genuine inputs forces stopping here too, since every finite prefix is realizable.
3. This argument does not imply a lower bound for an algorithm with an input-dependent unbounded stopping time in the second setting, for bounded-error randomized algorithms or for probes off the line. A given target's arbitrary local coefficients need not equal the square pattern. A support cap changes the question. With only the k positive heights and center to preserve, convex reduction needs at most k+2 folded modes per field. Adding N coefficient constraints costs at most N more per field by Carathéodory.
4. The equal finite readings hide genuinely different functions. The [E9 support inequality](../mirror/LAW.md) would detect the foreign fields using a suitable pair of real reflections. There is no conflict with the identity theorem for analytic functions.

## Proof

### 1. Construct large fields with many small split primes

Fix an odd auxiliary prime $r>N$ and let $\mathcal P$ be the primes between $X/2$ and X, with X large enough to avoid r and the primes at most N. Set

$$M=8r\prod_{3\le p\le N,\ p\ {\rm prime}}p\prod_{p\in\mathcal P}p.$$

Take squarefree $d\equiv-1\pmod M$ of order $M^4$. Then $-d$ is fundamental and each of these primes, including 2, splits. Within any prescribed fixed window $aM^4<d<bM^4$ with $0<a<b$, there are many choices. Indeed expansion of the squarefree indicator gives

$$ (b-a)M^3\sum_{(\ell,M)=1}\frac{\mu(\ell)}{\ell^2}+O_{a,b}(M^2). $$

For each $\ell\le\sqrt b M^2$ coprime to M, exactly one residue modulo $M\ell^2$ satisfies both congruences. Summing the rounding errors and extending the main sum gives the displayed error. Its main factor is at least $1/\zeta(2)$. By the prime number theorem $\log d\asymp X$. No distribution of primes in growing arithmetic progressions is required.

### 2. Program the weights using character orthogonality

For each split prime choose a prime ideal $\mathfrak p$ above it. On the h characters of the class group, put

$$ w_\chi=\frac{1}{h}(1-\Re(\chi(\mathfrak r)^2))
          \prod_{p\in\mathcal P}(1+u_p\Re\chi(\mathfrak p)),
          \qquad -1\le u_p\le1. $$

Every weight is nonnegative. The first factor kills every real character, including the trivial one. Expand each real part as the average of a character and its inverse. Every resulting term corresponds to a primitive ideal I, choosing at most one orientation above each prime, with exponent two if r occurs. Its norm A is at most $r^2\prod_{\mathcal P}p=O_r(M)$. An inverse orientation uses the conjugate ideal.

No nonempty term is principal. A nonrational algebraic integer has norm at least $d/4$. A rational generator would require balanced valuations above each split prime, excluded for these nontrivial I. Orthogonality therefore gives total weight exactly 1. Likewise the contribution at $n\le N$ of any nonempty term requires a principal product IJ with $\mathrm N J=n$. Its norm is less than $d/4$ and J cannot balance any prime of I since all those primes exceed N. Only the identity term remains and rational principal ideals give exactly the square indicator.

For the full L-series, averaging with a term labelled I retains exactly the partial zeta of the inverse ideal class. This is the half lattice sum attached to the primitive form of leading coefficient A from that ideal. Indeed ideals J with IJ principal correspond to generators in I modulo the two units. A primitive ideal admits a basis with a rational vector A and one complementary vector, giving the norm form divided by A. Shearing the basis makes $|b|\le A$ in $Q(x,y)=Ax^2+bxy+Cy^2$. Orientation does not affect its leading term.

### 3. Expand the partial series at great height

Let $H=\sqrt d/(2A)$ and $E_Q(s)=\tfrac12\sum_{v\ne0} Q(v)^{-s}$ by continuation. Poisson summation in x, or the [Chowla–Selberg formula, §14](https://arxiv.org/abs/2303.02520), gives

$$ E_Q(s)= A^{-s}\left[\zeta(2s)+
 \frac{\sqrt\pi\,\Gamma(s-\tfrac12)}{\Gamma(s)}
 \zeta(2s-1)H^{1-2s}\right]+\text{remainder}. $$

The omitted term inside the brackets is

$$\frac{4\pi^s H^{1/2-s}}{\Gamma(s)}
 \sum_{m\ge1} m^{s-1/2}\sigma_{1-2s}(m)\cos(\pi mb/A)K_{s-1/2}(2\pi mH).$$

At fixed heights on the critical line its absolute value is $O_t(e^{-2\pi H})$ for $H\ge1$, using $|K_{it}(x)|\le K_0(x)\le\sqrt{\pi/(2x)}e^{-x}$ from the integral representation. Here $H\gg M$. Even the crude sum of absolute expansion coefficients $2^{1+|\mathcal P|}$ leaves an error tending to zero uniformly in the controls. Summing direct terms over the oriented subsets gives exactly

$$ P(s)=(1-r^{-2s})\prod_{p\in\mathcal P}(1+u_p p^{-s}),\qquad
 A_j=\zeta(2s_j)P(s_j). $$

Define the unit $U_d(t)$ by normalizing $\Gamma(1/2+it)(\sqrt d/(2\pi))^{it}$ to modulus one. The completed reflection makes $U_d(t)F(1/2+it)$ real for a one-field sum. The reflected constant term is the conjugate of the direct term in these coordinates, by the zeta functional equation. Hence for $t_j>0$

$$ U_d(t_j)F(s_j)=2\Re(U_d(t_j) A_j)+o(1). $$

At the center, putting $s=1/2+\epsilon$ cancels the two simple poles. The finite part in brackets is $\log H+\gamma-\log(4\pi)$. Therefore

$$ F(1/2)=P(1/2)\left[\tfrac12\log d+\gamma-\log(8\pi)
         +\frac{P'(1/2)}{P(1/2)}\right]+o(1). $$

This center calculation is essential. Ignoring it would give no control on total weight and central amplitude simultaneously.

### 4. Small controls move all logarithms independently

Prescribe $P(1/2)\sim2c/\log d$ and approximate arbitrary nonzero complex $A_j$ of bounded modulus bounded away from zero. Divide out the auxiliary factors and the $\zeta(1+2it_j)$ factors, which are finite and nonzero by the classical zero-free line theorem for zeta. Choose complex logarithms with arguments in $[-\pi,\pi]$. The desired real vector of logarithms has norm $O(\log X)$, including the center.

Linearize the block product by using columns
$$p^{-1/2}(1,\cos(t_j\log p),-\sin(t_j\log p))_{j=1}^k,$$
where the leading 1 appears once. Let V be the matrix of these columns. After rotating each cosine-sine pair by the phase of X, $(\log X)VV^\top$ tends by the prime number theorem to the Gram matrix of the corresponding functions on $[1/2,1]$ under $dy/y$, using $\log y$ in place of $\log p$. This matrix is positive definite by linear independence of exponentials at distinct frequencies $0,\pm t_j$. For desired vector b take $u=V^\top(VV^\top)^{-1}b$. Uniformly,

$$ \max_p |u_p|=O((\log X)^2/\sqrt X),\qquad
 \sum_p |u_p|^2/p=o(1). $$

Thus the weights are legal and replacing the linearization by the exact logarithms costs $o(1)$. At the center this is a **relative** approximation to $2c/\log d$. Also $|P'/P|=O((\log X)^2)=o(\log d)$ there, by summing the logarithmic derivatives and using $|\mathcal P|=O(X/\log X)$. The central value tends to c.

For any bounded desired real Hardy coordinates $b_j$, choose $A_j=\overline{U_d(t_j)}(b_j/2+i)$. This stays bounded away from zero even if $b_j=0$. The estimates apply uniformly to these d-dependent choices, to bounded coordinates and to c in compact positive intervals.

### 5. Turn approximation into exact equality

For one fixed large d repeat the preceding construction for each corner of a small box around the desired vector $(c,b_1,\ldots,b_k)$, keeping every central coordinate positive. If the box has half-width $\rho$, choose X so that every approximation error is strictly below $\rho$ in every coordinate. In every nonzero linear direction v the ideal maximizing corner scores $\rho\|v\|_1$ above the desired point. The perturbed corner still scores strictly above it. By convex separation the desired point is in the convex hull of the actual wave packets. Their convex combination is an exact probability mixture at this d and preserves the square coefficients. No approximation is promoted to exact equality by rounding.

For two fields take two disjoint fixed windows as in step 1, with log separation close to some $\delta>0$ such that every $\sin(t_j\delta/2)\ne0$. Only finitely many discrete resonance sets must be avoided. Shrink the windows so these determinants stay bounded away from zero. The two unit directions $\overline{U_{d_1}(t_j)}$ and $\overline{U_{d_2}(t_j)}$ span the complex plane over the reals. Solve the two-by-two real system for real Hardy coordinates whose half-sum in these frames is $z_j$. These coordinates are uniformly bounded. Apply the one-field conclusion separately with the same c and average the results. This proves the claim.

## Status and related work

[Hidehiko Mishou, *The universality theorem for class group L-functions*](https://www.impan.pl/shop/en/publication/transaction/download/product/83001) studies approximation in the open strip $1/2<\Re s<1$. The question above concerns exact finite interpolation on its boundary and allows positive mixtures. The construction uses standard analytic ingredients, including the [binary theta correspondence](https://mast.queensu.ca/~kani/papers/2013K.pdf#page=2), the prime number theorem, finite character orthogonality and convex separation. No literature priority is asserted.

The asymptotic proof is distinct from the small explicit example. Its squarefree discriminants need not be prime and its fields can be much larger. It says nothing about exact central target zero or a negative central target. It gives no way to recover values on a continuum from the finite observations. The eight Lean statements verify the dual corner inequality, positivity of a density factor, phase algebra, a prime threshold and conditional decision-tree impossibility. The analytic estimates and the passage from approximate packets to their exact convex hull still require mathematical review.
