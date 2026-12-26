# When a finite choice of points must depend on the signal

Research-Gate: diagnostic mathematical result. No optimization, promotion or assertion of priority.

[Plan](PLAN.md) · [Examples and costs](REPORT.md) · [Algebra checked in Lean](Adaptive.lean) · [Prior reflection argument](../mirror/LAW.md) · [Critical-line interpolation](../line/LAW.md)

## A separation in the value-oracle model

Consider a finite normalized positive mixture
$$F(s)=\sum_i w_i L_{d_i}(s,\chi_i), \qquad w_i>0,\quad\sum_i w_i=1.$$
Here $-d_i$ is a fundamental imaginary quadratic discriminant, $d_i>4$, and $\chi_i$ is an unramified ideal class character with $\chi_i^2\ne1$. Use the ordinary ideal series continued analytically, so $a_i(1)=1$. Inverse characters give the same series. The components are genuine infinite automorphic series. The sum need not be a single eigenform or Euler product.

**Question.** Does the entire support have one discriminant? Several modes at that discriminant are allowed. The observer knows the model. It has no bound on discriminants or mode count. One oracle query measures the same F at one point, including both quadratures at a complex point.

* **Fixed observations.** For every finite list of complex sites and every finite list of ordinary Dirichlet coefficients, there exist a one-field signal and a two-field signal with disjoint field supports returning exactly the same observations. Each outside field contributes half the mass. All three discriminants can be arbitrarily large.
* **Adaptive observations.** Four exact real values always suffice. With five, the maximum distance of any query from the critical line can be made logarithmic in the scale inferred from the first answer. With a public upper bound U on a possible common discriminant, four preassigned real sites at distance at most $\lceil\log_2 U\rceil+7$ suffice.

This is an upper bound on adaptive queries and a lower bound against **every fixed finite set**, regardless of its cardinality. No optimality of four or five adaptive queries follows. The quantifiers matter. The bad signals can change with the list. The result also rules out a controller restricted to a known finite union of menus. It leaves open private random continuous sites, derivative oracles, bounded mode counts and general measurements of the entire function.

## 1. A local family of attainable value vectors

Include conjugates and reflected points $s\mapsto1-s$. By the real coefficients and the functional equation
$$\Lambda_d(s)=\left(\sqrt d/(2\pi)\right)^s\Gamma(s)L_d(s)=\Lambda_d(1-s)$$
it suffices to work with representatives $\Re s\ge1/2,\ \Im s\ge0$, then match the reflections. At nonpositive integers every component vanishes, so the corresponding positive integer may simply be included. A pole in the gamma factor there requires no division. The same reflection holds for a mixture within a single field.

In one field keep one real coordinate at each real representative strictly to the right, two at each nonreal representative strictly to the right, and one at each critical height. At $s=1/2+it,\ t>0$ use the real coordinate $U_d(t)F(s)$ with
$$U_d(t)=\frac{\Gamma(s)}{|\Gamma(s)|}\left(\frac{\sqrt d}{2\pi}\right)^{it}.$$
Use $F(1/2)/\log d$ at the center. Include the center even if absent. Denote this finite real vector space by V. Its coordinates use the field's own frame. The required agreement between fields will be enforced in ordinary, unrotated values.

Fix N at least 1 and at least every coefficient index requested. Fix a prime $r>\max(N,2)$. Additional odd primes $p>N$ distinct from r will serve as controls. We will only need finitely many. Let $d$ be large, squarefree and $-1$ modulo eight times the product of all these primes including r. Then $-d$ is fundamental and these primes split. Pick one prime ideal above each.

At class number h take the neutral weights and their single-prime perturbations
$$w_\chi^{(0)}=\frac{1-\Re(\chi(\mathfrak r)^2)}h,\qquad
 w_\chi^{(p,\pm)}=w_\chi^{(0)}(1\pm\Re\chi(\mathfrak p)).$$
They are nonnegative and kill all real characters. Discard zero terms. For sufficiently large d every such vector has total mass 1 and gives $a(n)=\mathbf1_{\{n\ {\rm square}\}}$ through N. Indeed the real parts expand into averages over orientations. Each nonempty term corresponds to an integral primitive ideal I of norm $A\in\{r^2,p,r^2p\}$. A nonrational generator has norm at least $d/4$. A rational generator requires balanced exponents above each split prime. For any ideal J of norm at most N, IJ has norm below $d/4$ and J cannot balance those primes. Character orthogonality kills all nonempty terms. For the empty term the only surviving ideals up to N are rational principal ideals. At norm 1 this proves normalization.

### Limiting coordinates

Orthogonality applied to all coefficients gives the partial zeta for the inverse class of I, continued from absolute convergence. Its half-lattice form has leading coefficient A, middle coefficient b and height $H=\sqrt d/(2A)$ as in [E10, §§2–3](../line/LAW.md). For these fixed A the constant terms of the [Chowla–Selberg expansion, §14](https://arxiv.org/pdf/2303.02520) are
$$A^{-s}\left[\zeta(2s)+
\frac{\sqrt\pi\,\Gamma(s-\tfrac12)}{\Gamma(s)}\zeta(2s-1)H^{1-2s}\right].$$
The Bessel series is exponentially small up to fixed polynomial factors. For fixed complex order $\nu$, the integral for $K_\nu(x)$ bounds it by $\sqrt{2\pi/x}\exp(-x+(\Re\nu)^2/(2x))$ for $x>0$. Only finitely many sites and fixed ideals occur.

Put $P_0(s)=1-r^{-2s}$, $P_{p,\pm}(s)=P_0(s)(1\pm p^{-s})$. Summing the two displayed terms with the corresponding orientation coefficients gives the following limits, using P for the applicable polynomial.

* To the right of the line the value is $\zeta(2s)P(s)+o(1)$. The second term includes $(\sqrt d/2)^{1-2s}P(1-s)$. At $s=1$ the zero $P(0)=0$ cancels the pole of $\zeta(2s-1)$, leaving $O(d^{-1/2})$.
* At a positive critical height the real coordinate is $2\Re[U_d(t)\zeta(2s)P(s)]+o(1)$ by zeta reflection.
* At the center the two simple poles cancel. The constant in brackets is $\log H+\gamma-\log(4\pi)$. Division by $\log d$ gives $P(1/2)/2+o(1)$.

### Full dimension from prime directions

First take a sequence of real log scales $L\to\infty$ along which all $U_{\exp L}(t)$ converge. This uses compactness and is done **before** fixing the control primes. For each p consider the limiting vector of the plus perturbation minus the neutral packet at these phases. At a right representative this is $\zeta(2s)P_0(s)p^{-s}$, with both quadratures when applicable. At positive critical heights the coordinate is twice the real part of the corresponding phase-corrected term. At the center it is $P_0(1/2)p^{-1/2}/2$. All multipliers are nonzero by absolute convergence or the classical zero-free line for zeta.

These vectors span V. Otherwise some nonzero real functional annihilates every prime vector. Its response is a sum of $p^{-\sigma}T_\sigma(\log p)$ with real trigonometric polynomials at distinct frequencies within each real part. Take the least surviving $\sigma$. Its polynomial tends to zero along $\log p$. The prime number theorem gives vanishing gaps of consecutive prime logarithms. The derivative is bounded, so the polynomial tends to zero on the full positive ray. Its mean square then vanishes, contrary to the sum of squared moduli of its distinct Fourier coefficients. No quadrature coefficient can disappear through a zero multiplier. Repeating eliminates every row.

Select a finite basis of primes. For a field d let $v_d$ be its neutral vector and $B_d$ the matrix of actual plus directions. The minus directions are their exact negatives by linearity. Thus **every**
$$v_d+B_du,\qquad \|u\|_1\le1$$
is attainable, taking weight $|u_p|$ on the corresponding signed perturbation and the remaining mass on the neutral weights. The limiting matrix is invertible. For phases sufficiently near their limits, and then large d, $\|B_d^{-1}\|_{\infty\to1}$ is bounded by a single constant. Consequently the attainable set contains a fixed positive-radius box about $v_d$. This is the step that makes exact matching possible even though the expansions above are asymptotic.

## 2. Match both sides of the reflection simultaneously

Fix a sufficiently small $\delta>0$. On a subsequence choose three allowed d with
$$\log d_-=L-\delta+o(1),\quad \log T=L+o(1),\quad \log d_+=L+\delta+o(1).$$
The modulus M above is now fixed. Squarefree integers $-1\bmod M$ up to X have count $X M^{-1}\prod_{\ell\ \mathrm{prime},\,\ell\nmid M}(1-\ell^{-2})+O_M(\sqrt X)$ by expanding the squarefree indicator. Windows of width $X^{3/4}$ suffice. All three sets of phases lie within the common invertibility neighborhood for small $\delta$ and large L.

Take the neutral packet at T. For each representative strictly to the right write $w=s-1/2$, $a=(d_-/T)^w$, $b=(d_+/T)^w$ and let y be the ordinary target value. Ask the outer fields for
$$ y_-=\frac{2(b-1)y}{b-a},\qquad y_+=\frac{2(1-a)y}{b-a}. $$
These numbers solve both $y_-+y_+=2y$ and $ay_-+by_+=2y$. The second equation is the reflected value after common factors are removed. At a positive integer it imposes a harmless additional constraint. The denominator is nonzero by distinct moduli. For fixed $\delta$ and growing L the two multipliers tend to $2(e^{w\delta}-1)/(e^{w\delta}-e^{-w\delta})$ and its counterpart. Both approach 1 with error $O_s(\delta)$. Thus both desired coordinates approach their own neutral coordinates in the successive limits $L\to\infty$ and $\delta\to0$.

At $t>0$ let $h=U_T(t)y$ be the real target coordinate. In the middle frame the outer directions are $e^{i\theta_\pm}$ with $\theta_\pm=-t\log(d_\pm/T)/2$. Solve
$$e^{i\theta_-}h_-+e^{i\theta_+}h_+=2h,\qquad
h_-=\frac{-2h\sin\theta_+}{\sin(\theta_--\theta_+)},\qquad
h_+=\frac{2h\sin\theta_-}{\sin(\theta_--\theta_+)}.$$
For sufficiently small fixed $\delta$ the directions are nonparallel at every requested positive height. Their amplitude factors tend to $1/\cos(t\delta/2)$ and the outer neutral coordinates change continuously with phase. At the center give each field the same unscaled central value, so its scaled coordinate differs by a factor $\log T/\log d_\pm\to1$ from the middle one.

There are finitely many coordinates. Take $\delta$ small enough for the limiting displacements to be strictly inside the uniform boxes, then L large enough to put all actual requested packets there. Convex combinations realize them **exactly** at both outer fields with common weights across sites. Their equal mixture has every required observation, including the coefficient prefix. The support test below shows these are genuinely different functions. This argument needs no conjectural distribution of L-values.

The mechanism is local dimension. The fields need only track a narrow neighborhood of one chosen packet. They do not have to realize arbitrary large values throughout the complex plane.

## 3. Why a measurement chosen after the first answer escapes

For integers $j\ge3$ set $s_j=1/2+j$ and take real readings
$$ R_j=F(s_j),\quad W_j=(4\pi^2)^j\frac{\Gamma(1-s_j)}{\Gamma(s_j)}F(1-s_j)
 =\sum_i w_i d_i^j L_i(s_j).$$
The correction uses j alone. For each component the ideal count gives $|a_i(k)|\le\tau(k)\le k$, so
$$ |L_i(s_j)-1|\le B_j=2^{1-j}\left(1+\frac2{j-2}\right)<1.$$
If all fields coincide, the apparent magnitude $(W_j/R_j)^{1/j}$ must be the **same positive integer** for every j. If a complete pair at m yields no such candidate, reject. Otherwise call the candidate T. One matching pair can hide simultaneous contributions from below and above T.

For $n>m$ write $D_j=W_j/T^j-R_j$, $x_\pm=1\pm 1/T$ and
$$K(x)=\frac{x^n-1}{x^m-1},\quad
 A=K(x_-)\frac{1+B_n}{1-B_m},\quad
 B=K(x_+)\frac{1-B_n}{1+B_m}.$$
Use $K(1)=n/m$. This function increases by convexity of the power $z^{n/m}$. For one component at $x=d/T\ne1$ the ratio of its defects is $K(x)L_i(s_n)/L_i(s_m)$. Below T that ratio is at most A and the first defect is negative. Above T it is at least B and the first defect is positive. Whenever $A<B$, the [E9 inequality](../mirror/LAW.md) gives
$$ S=D_n-\frac{A+B}{2}D_m\ \ge\
 (1-x_-^m)(1-B_m)\frac{B-A}2 \sum_{d_i\ne T}w_i.$$
Every on-target term is zero. Only positivity and the common reflection law with bounded envelopes were used. Exact zero therefore decides the support question.

**Four without a bound.** Use $m=3$, infer T and choose $n=6T$. As in [E9](../mirror/LAW.md), $B_3=3/4$, $B_n\le3/64$, $(1+1/T)^{6T}\ge64$ and $(x_+^3-1)/(1-x_-^3)\le7$. Hence $A(1-x_-^3)\le67/16$ and $B(1-x_-^3)\ge549/112$, giving strict separation. The index can be very large.

**Five without a bound.** A single reading $W_3$ first supplies a public upper limit for this signal. Under every one-field explanation, $W_3=d^3R_3\ge d^3/4$. Take $U=\lceil(4W_3)^{1/3}\rceil$. This bounds only the common candidate. An arbitrarily small contaminant may have much larger discriminant. Now use the following bounded schedule.

**Four with a bound.** Fix $m=\lceil\log_2 U\rceil+6$ and $n=m+1$ in advance. Reject a first-pair candidate exceeding U. For any remaining candidate, $K(x)$ equals $(m+1)/m$ times the mean of t weighted by $t^{m-1}$ between 1 and x. On the lower interval the mean is at most 1. On the upper interval the increasing density gives at least the midpoint $1+1/(2T)$, by pairing points symmetrically. Thus
$$\frac{K(x_+)}{K(x_-)}\ge1+\frac1{2U},\qquad
 e=B_m\le\frac{3}{64U},\quad B_n\le e.$$
But $((1+e)/(1-e))^2=1+4e/(1-e)^2<1+1/(2U)$. Even both envelope errors together cannot close the gap. This proves $A<B$, with coefficient of off-target mass at least a constant times $1/U^2$ since $1-x_-^m\ge1/U$. The pilot is useful because normalization makes a single reading a scale bound. If an external source already supplies U, omit it.

### Limits of the claim

The fixed panel fails in the absence of a public bound even with exact complex arithmetic. Allowing T-dependent sites changes the experiment. Finite precision still permits arbitrarily small foreign mass to hide on the finite path of a one-field source. The [implementation](observer.py) returns a rejection, an upper bound or unresolved status. It never certifies exact purity at finite precision. Charges for a gamma-corrected oracle and the physical generation of the continued wave must be kept separate.

[Eight verified Lean statements](kernel.json) include the logical fixed-list obstruction conditional on realizability, the reflection split and its deviation, an affine identity, the pilot bound, the cleared distortion inequality, an integer-gap lemma and the conditional score test. The rank argument, analytic continuation, phase limits, arithmetic realization and correctness of the computational enclosures remain mathematical and computational work outside Lean. This is an internal derivation offered for scrutiny.

## 4. A stronger obstruction found after the run

**Adaptivity confined to the closed right half of the plane.** No deterministic observer with a uniform finite query budget can decide the question if it can ask for arbitrary values with $\Re s\ge1/2$ and arbitrary ordinary coefficients, even with exact answers. This is distinct from §2. There we could construct a collision after seeing a list. Here a single rule for the replies works before the observer picks any sites.

Answer every coefficient query with the square indicator. Answer all point queries using
$$G(s)=
\begin{cases}
\zeta(2s)&\Re s>1/2,\\
1&s=1/2,\\
0&\Re s=1/2,\ \Im s\ne0.
\end{cases}$$
The discontinuity is intentional. We need **every finite restriction** to be realizable by both types of signal. We make no assertion that the whole response is analytic.

### Two prime ranges control different parts of the observations

Take any finite restriction. Let N exceed its coefficient indices. Include the center and use positive critical heights as before.

1. **Strictly right coordinates.** First select a basis of control primes $p>N$ by the rank proof in §1, using the limiting multiplier $\zeta(2s)$ with the factor $1-r^{-2s}$ provisionally set to 1. The resulting signed vertices $\zeta(2s)(1\pm p^{-s})$, interpreted jointly in the real coordinates for all strict-right sites, enclose the desired vector $(\zeta(2s))_s$ with positive interior margin. Now fix a sufficiently large filter prime r. Multiplying these finitely many vectors coordinatewise by $1-r^{-2s}$ preserves strict inclusion. If no such sites occur use the neutral vertex alone.
2. **Critical coordinates.** For each large X include the whole additional prime block $\mathcal B=(X/2,X]$ in the splitting modulus M, together with 8, the filter prime and the earlier controls. Choose **one** squarefree $d\equiv-1\bmod M$ in $[M^4,2M^4]$ before choosing any of the vertex weights. Use this same d for every vertex of this construction. Squarefree counting and the expansion bounds are [E10, §§1–3](../line/LAW.md). In particular $\log d\asymp X$, all oriented products have norm $O_r(M)$, and their Bessel remainders remain negligible even after summing the expanding block. The real-part filters still give total weight one and the required coefficient prefix.
3. **Simultaneous reach.** Over each right vertex multiply its character weights by $\prod_{q\in\mathcal B}(1+u_q\Re\chi(\mathfrak q))$. The extra factor in P is $\prod(1+u_q q^{-s})$. Use the [E10 logarithmic construction, §4](../line/LAW.md) separately for every corner of a small **unscaled** box about the vector of central value 1 and zero Hardy coordinates. The fixed factors are nonzero at the heights and positive at the center. Prescribe $P(1/2)\sim2c/\log d$ for each corner's $c>0$. Prescribe $\zeta(2s)P(s)$ near $\overline{U_d(t)}(b_t/2+i)$ to obtain Hardy coordinate $b_t$ without taking any logarithm of zero.
4. **The block leaves the right vertices in place asymptotically.** The logarithm targets in step 3 are $O(\log X)$. The prime-block linear map uses columns $q^{-1/2}$ times the constant, cosine and sine rows at the requested heights. After unit rotations the Gram matrix times $\log X$ converges by the prime number theorem to a positive definite integral Gram matrix, by independence of those frequencies. The minimum Euclidean norm solution therefore has $\max|u_q|=O((\log X)^2/\sqrt X)$. The quadratic log error is $o(1)$, and the center logarithmic derivative is $O((\log X)^2)=o(\log d)$. At each strict-right site of real part $\sigma$ the extra log factor is $O(X^{1/2-\sigma}\log X)=o(1)$. Its reflected term also tends to zero. For clarity, in the reflected expansion the extra product is evaluated at $1-s$, where that last log estimate need not hold. Its modulus is bounded by $\prod_{q\in\mathcal B}(1+|u_q|q^{\sigma-1})$. The next paragraph gives the required bound.

For $1/2<\sigma\le1$, the reflected product has log modulus bounded above by $O(X^{\sigma-1/2}\log X)=o(X)$, whereas the prefactor decays as $d^{1/2-\sigma}$. At $s=1$ the filter cancels the simple pole, with the same bound on the remaining product. For $\sigma>1$ even the crude bound $2^{|\mathcal B|}M^{\sigma-1}$ suffices since $d\asymp M^4$. The direct term and critical estimates therefore apply jointly.

The limiting joint vertices span the product of the right polytope and the critical box. The target lies in its interior. Perturbing the finite vertex list by less than the interior radius keeps it inside the convex hull, by testing all unit linear functionals. Thus the finite restriction is realized **exactly within this one field**. Use two distinct choices of d and average the resulting two packets. The latter cannot have an alternative single-field presentation. Indeed $W_j^{1/j}\to d_{\max}$ and $W_j/d_{\max}^j$ tends to the mass there, which is $1/2$ instead of 1. This also independently distinguishes the functions of §2.

A deterministic observer run on G must stop by its uniform budget because every finite prefix through that budget is realizable. Realize its path by both a single- and a two-field mixture. Their replies force the same decision, contradicting correctness. The [E10 Lean decision-tree lemma](../line/PhaseLine.lean) covers the conditional logic. This argument gives no impossibility for a process that may take arbitrarily many finite steps depending on its input, or for randomized success guarantees. Nor does it apply when the next query may be a left-side reflection.

**Noisy gas data, even continuously sampled.** In $\Re s\ge1+\epsilon$ two such signals agreeing through N differ uniformly by at most $2\sum_{n>N}\tau(n)n^{-1-\epsilon}$, tending to zero. A fixed adversarial absolute error budget therefore permits the same continuous data for one and two fields, even when the foreign field mass is substantial. Exact continuous data are different by analytic uniqueness. This bound does not describe an exact rounding oracle with arbitrarily locatable thresholds.

This section is a post-run deduction. Two Sol reviewers examined the product geometry, the order of choices and the stopping quantifiers. The reflected product estimate is included explicitly because control of the direct term alone would leave a gap. No new signals or fitted parameters were used.
