# E26 · A coefficient is an intercept

Research-Gate: diagnostic theory and finite falsification. Conditional on the stated wave model.

[Evidence](REPORT.md) · [Design](design26.py) · [Reader](reader26.py) · [Integer checks](verify26.py) · [Lean](Amplitude.lean)

## 1. An infinite wave with a single phase

Take any probability mixture of nontrivial ideal class characters in one of the imaginary quadratic fields used here. Write $L(s)=\sum a_n n^{-s}$ in its half-plane of absolute convergence and $A=\sqrt d/(2\pi)$. The coefficient $a_1=1$. Every coefficient is real by conjugation, and $|a_n|\le \tau(n)\le n$ since prime-power ideal counts are at most the exponent plus one. These linear facts survive positive normalized mixtures. The Euler product generally does not.

On the critical line put
$$H(t)=A^{1/2+it}\Gamma(1/2+it),\qquad F(t)=H(t)L(1/2+it).$$
With
$$f(u)=e^{u/2}\sum_{n\ge1}a_n\exp(-ne^u/A)$$
we have $f(-u)=f(u)$ and $F(t)=\int_{\mathbb R} f(u)e^{itu}\,du$. Indeed the ideal-class theta differences lose their constant and pole terms, then transform by inversion with weight one. Substituting $x=e^u$ gives the formula by Mellin transformation and continuation. See [E19's theta derivation](../critical/LAW.md) and [class conventions](../menu/LAW.md). The exponential decay at both ends justifies this integral for real $t$, including zero. In particular $F$ is real and even. The sign and magnitude of $F$ survive in the recorded quadratures even when the phase alone cannot identify any component.

This inference uses the infinite completed function. Evaluation on the line uses a tail-bounded continuation. No truncated Euler product or Dirichlet series on the critical line is substituted.

## 2. Error of inversion with a finite record

The height spacing is $\Delta=1/2$, so the period is $P=2\pi/\Delta$. For $0<u<P/2$, reconstruct
$$S_J(u)=\frac{F(0)+2\sum_{j=1}^J F(j\Delta)\cos(j\Delta u)}{P}.$$
The infinite sum equals $\sum_{m\in\mathbb Z} f(u+mP)$ by [Poisson summation](https://dlmf.nist.gov/1.8.iv). The following two independent bounds cover the difference between $S_J(u)$ and $f(u)$ for exact samples.

**Other periods.** For $v\ge0$, let $q(v)=\exp(-e^v/A)$ and $B(v)=e^{v/2}q(v)/(1-q(v))^2$. Evenness and the coefficient bound give $|f(\pm v)|\le B(v)$. At $v_0=P-u$ the code checks $e^{v_0}/A>1$. On this ray $B$ decreases and
$$\frac{B(v+P)}{B(v)}\le \rho=\exp(P/2-(e^P-1)e^{v_0}/A)<1.$$
Both tails together contribute at most $2B(v_0)/(1-\rho)$.

**Unobserved heights.** The defining theta series is locally uniformly convergent on $|\Im u|<\pi/2$, where evenness extends by analytic continuation. Shift the entire Fourier contour by $i\,\operatorname{sgn}(t)\eta$ with $\eta=1.25$. The end segments vanish by uniform decay. Write $c=\cos\eta>0$ and $q_0=\exp(-c/A)$. The absolute integral on the displaced line before the Fourier factor is bounded by
$$2\int_0^\infty \frac{e^{v/2}e^{-c e^v/A}}{(1-q_0)^2}\,dv
\le C=\frac{2Aq_0}{c(1-q_0)^2}.$$
The inequality uses $e^{v/2}\le e^v$ for $v\ge0$. Hence $|F(t)|\le C e^{-\eta |t|}$. The unobserved Fourier terms contribute at most
$$D_J=\frac{2C}{P}\frac{\exp[-\eta(J+1)\Delta]}{1-\exp(-\eta\Delta)}.$$
This is a sufficient bound, usually conservative. A lack of a certificate at a smaller $J$ proves no lower bound on measurement cost.

## 3. Cancel several coefficients with the same readings

Set $X=e^u/A$ and $z=e^{-X}$. Removing $a_1$ and dividing by $2z^2$ gives
$$g(z)=\frac{e^{-u/2}f(u)-z}{2z^2}
=\tfrac12(a_2+a_3z+a_4z^2+\cdots).$$
Our target is $g(0)$. Driving $z$ close to zero suppresses the tail but scales up observation errors. Instead take $r$ distinct nodes and use [Lagrange interpolation](https://dlmf.nist.gov/3.3.i) at zero with $\lambda_i=\prod_{j\ne i}z_j/(z_j-z_i)$. The weights sum to one and cancel powers 1 through $r-1$. The rest of the infinite expansion is controlled by the rational identity
$$\sum_i\frac{\lambda_i}{1-z_i t}-1=
\frac{(-1)^{r-1}t^r\prod_i z_i}{\prod_i(1-z_i t)}.$$
Multiplying through by the denominator leaves a degree-$r$ numerator with its first $r$ terms zero and the displayed leading coefficient. For $0<z_i<1$, all remaining coefficients have the same sign. Weight the absolute coefficients of $t^k$ by $(k+2)/2$ using one derivative and evaluation at $t=1$. This gives the uniform error
$$E_\mathrm{series}=\frac12\prod_i\frac{z_i}{1-z_i}
\left(r+2+\sum_i\frac{z_i}{1-z_i}\right).$$
The selected nodes are $z_i=2^i e^{-4.5}$ for $i=0,\ldots,4$. The weights are **$(1024,-960,280,-30,1)/315$**. Thus the instrument removes $a_3,a_4,a_5,a_6$ exactly in the infinite series. It spends no extra sample to obtain those five scales. It also discards distinctions that depend on the very terms it cancels.

For fixed node ratios, the asymptotic series error is $O(z^r)$. For a bound $E$ on the error in $f$, the amplified term is at most $O(Ez^{-2})$ where $u>0$. Balancing gives a guide of order $E^{r/(r+2)}$ in a regime where the period and cutoff permit those nodes. It is neither an exact observed exponent nor a uniform limit at fixed sampling spacing.

## 4. One linear measurement and its full budget

Define $b_i=\lambda_i e^{-u_i/2}/(2z_i^2)$ and
$$h_j=\frac{2-\mathbf1_{j=0}}{P}H(j\Delta)\sum_i b_i\cos(j\Delta u_i).$$
The single real forecast is $\sum_{j=0}^J\Re(h_j L_j)-\sum_i\lambda_i/(2z_i)$. Given independent component bounds $\delta$ the reading contribution is at most
$$E_\mathrm{in}=\delta\sum_{j=0}^J (|\Re h_j|+|\Im h_j|).$$
This combines repeated uses of the same observation **before** taking absolute values. The total preflight radius is
$$E_\mathrm{series}+\sum_i|b_i|\frac{2 B(P-u_i)}{1-\rho_i}
+D_J\sum_i|b_i|+E_\mathrm{in}.$$
Arb bounds every term. The code rounds each bound upward to units $2^{-80}$ with an extra unit. The computed center incurs its own outward error at release. Designs reserve 1% of tolerance for this last step. None of the four preflight terms depends on a source weight, prime response, class order or acquired sample.

## 5. The projection of the simplex is a moment polygon

The split ideal above 2 generates a cyclic group of odd order $h=2n+1$. In the nontrivial modes up to inversion let $x_j=\cos(2\pi j/h)$, $1\le j\le n$. A probability mixture on these modes is a point of $\Delta^{n-1}$. At a split prime above the $k$th power of the generator, the normalized response is
$$c_k(w)=\sum_j w_j \cos(2\pi kj/h)=\mathbb E_w[T_k(x)].$$
This is independent of which conjugate prime ideal is chosen. For $k=1$ the new question is exactly $g(0)$. For $k=2$ it is $2\mathbb E_w[x^2]-1$. In particular
$$c_2-(2c_1^2-1)=2\operatorname{Var}_w(x).$$
This is a point where applying a pure-state identity to a mixture would erase real information.

All attainable pairs are the convex hull of $(x_j,2x_j^2-1)$. At a fixed interior mean $m$ the upper envelope is the chord between the extreme knots. The lower envelope joins the adjacent knots bracketing $m$. A chord between $l$ and $h'$ has ordinate $2((l+h')m-lh')-1$. Its excess over the parabola is exactly $2(m-l)(h'-m)$. Thus the two endpoints of the vertical section are attainable. This gives **sharp** ambiguity for exact first-moment records, even with infinite input precision. A band around the mean only enlarges that set. The raw waves of the two blends may be different.

The response at a distant prime was identified using an arithmetic relation. Besides reduced-form representation, the grader independently searches for a primitive integer solution of $x^2+xy+(d+1)y^2/4=2^e p$ with $e=1,2$. Primitivity prevents conjugate factors above 2 from both dividing the generator, so the ideal above $p$ lies in inverse pair $\pm e$. The grader also evaluates every reduced shell at $p$, independently of that relation.

## Proof boundary

[Lean](Amplitude.lean) verifies the selected integer cancellation coefficients, a signed error bound, the chord mean and gap identities, a scalar compatibility bound and transfer by equality. [FormalGen](kernel.json) checked the statements and rejected a changed multiplier. Complex analysis, the interpretation of ideal classes, the implementation of interval arithmetic, and source acquisition remain outside the kernel proofs.

## 6. Prediction for a different experiment

Here is a way to extend the polygon argument without knowing which moments will be sufficient. Suppose a simplex state $w$ yields the real readings $Bw+e$, where $|e_i|\le \delta_i$. For any target $c^\top w$, the worst conditional answer radius over legal records is exactly
$$
\inf_{\alpha,\beta}
\left(\left\|c-\alpha\mathbf1-B^\top\beta\right\|_\infty
+\sum_i\delta_i|\beta_i|\right).
$$
The candidate linear reading $\alpha+\beta^\top y$ gives the upper bound. To attain the lower bound, take half a difference $v=(w-w')/2$. It has $\mathbf1^\top v=0$, $\|v\|_1\le1$, and the two observations can coincide precisely when $|Bv|\le\delta$. Every such vector can be realized by placing twice its positive and negative parts in two probability vectors and adding the same remaining mass to both. The maximum of $c^\top v$ over those constraints equals the displayed infimum by finite linear programming duality. Equivalently, take the Lagrange multipliers of the zero sum and the two-sided measurement constraints and maximize over the unit one-norm ball. These rival states prove that arbitrary nonlinear readers cannot improve the worst-case guarantee under this exact model. This is a worst-case radius, not the exact ambiguity at each particular record.

If $B$ contains the first $k$ exact cosine moments, the rows together with the constant span polynomials through degree $k$ on the knots. The smallest uniform polynomial error on those knots is then exactly the worst residual radius. A suboptimal instrument can return a large interval even when this radius is small. Conversely a signed pair matching all the moments rules out a better universal guarantee.

This argument prices a **specified** observation matrix. In the wave experiment the matrix of pure modes is costly and unavailable to the reader. The next challenge is to realize the appropriate polynomial question from signed wave amplitudes without silently giving the observer that matrix. The identity supplies an audit target for that experiment.
