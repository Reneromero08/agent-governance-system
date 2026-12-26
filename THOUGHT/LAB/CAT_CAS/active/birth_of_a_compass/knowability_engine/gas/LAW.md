# What can survive a finite window on the gas line?

[E15 results](REPORT.md) · [Protocol](PLAN.md) · [Lean statements](Gas.lean) · [Replay](replay.sh)

Research-Gate: diagnostic theorem and counterexamples. All constants refer to the frozen instrument.

## 1. The unknown and the decision

Let $D$ contain the 78 magnitudes of negative fundamental discriminants in $[65409,65663]$. Take a normalized finite mixture
$$F(s)=\sum_i w_i L_{d_i,\chi_i}(s)=\sum_{n\ge1} a(n)n^{-s},\quad
 w_i\ge0,\quad \sum_i w_i=1.$$
Here $d_i\in D$ and $\chi_i$ is a nonreal character of the ideal class group of the imaginary quadratic maximal order of discriminant $-d_i$. Each component is the sum over nonzero integral ideals weighted by $\chi_i$ and inverse norm to power $s$. The weights $W_d=\sum_{i:d_i=d}w_i$ are the desired observables. The instrument has no list of active fields. A mixture need not itself have an Euler product.

For $\sigma=5/4$ the instrument observes $F(\sigma+it)$ within a complex disk of radius $\epsilon\max(1,|F(\sigma+it)|)$, $\epsilon=2^{-32}$. Errors can be chosen adversarially. The decision for each field is between $W_d=0$ and $W_d\ge1/4096$, under that promise. An absolute per-share error below $1/8192$ permits thresholding at $1/8192$. Small positive shares without a gap remain subject to the numerical interval.

## 2. Why a constant disappears and still carries the answer

Let $C_g(n)$ count ideals of norm $n$ in a class $g$. For an integral ideal $I$ representing $g^{-1}$ these ideals correspond to nonzero $v\in I$ with $|v|^2/N(I)=n$, modulo units, via $(v)/I$. The only units are $\pm1$. In a reduced basis this is a quadratic form $f=[a,b,c]$ with $4ac-b^2=d$. Complex conjugation pairs inverse classes and preserves norm, so the counts for a class and its inverse are identical. Every coefficient is real. Prime ideal splitting bounds the total number of ideals of norm $n$ by $\tau(n)$, hence $|a(n)|\le\tau(n)$.

For completeness, reduced bases admit $|b|\le a\le c$ by taking a shortest primitive vector and translating the second vector by it. The two signs of $b$ give inverse classes. In the strict interior the shortest vector is unique up to sign and the shortest independent choice up to its sign, so there is no extra identification. At $b=0$, $|b|=a$ or $a=c$ the reflection, translation or swap identifies the inverse. This is the usual [reduction of positive binary forms](../conductor/REPORT.md). Equivalently the form gives the ideal spanned by $a$ and $(b+\sqrt{-d})/2$, of norm $a$. Thus the enumeration uses $0\le b\le a\le c$, $3a^2\le d$, with multiplicity $m_g=1$ on these boundaries and 2 elsewhere. For each folded pair keep one column $C_g$, **without** multiplying that column by $m_g$.

By $4af(x,y)=(2ax+by)^2+dy^2$, the principal form ($a=1$) represents only squares for $n\le N=12288<\min D/4$. Its count $q(n)$ is 1 on squares and 0 elsewhere. The principal signal is identical across fields. For each nonprincipal folded class put
$$z_{dg}=-\sum_{i:d_i=d} w_i\sum_{u\in\{g,g^{-1}\}}\chi_i(u),$$
where a self-inverse class appears once. For a nontrivial character, multiplying the sum of its values by any character value leaves it fixed, so that sum is zero. The identity contributes 1. Consequently
$$\boxed{\ \sum_{g\ne1}z_{dg}=W_d,\quad |z_{dg}|\le m_g W_d,\quad q-a=A z\ },\qquad A_{n,dg}=C_g(n).$$
The entries of $z$ can have either sign. This identity works for arbitrary nontrivial class characters on any panel below its principal threshold. If the character constraint is dropped and a pure principal partial zeta is allowed, any two fields have exactly the same prefix. That counterexample concerns the relaxed prefix model only.

In a general linear model with free coordinates $z$, the field sums $H^Tz$ factor through the observation $Az$ exactly when $\ker A\subseteq\ker H^T$. Necessity follows by comparison with zero. Sufficiency follows by defining the map on $\operatorname{im}A$ by $Az\mapsto H^Tz$ and extending linearly. For the actual constrained class of positive mixtures, this condition is sufficient. A kernel vector need not be the difference of two admissible mixtures. We certify an approximate dual directly, so no rank assumption enters.

## 3. Exact rivals from the infinite family

Write $C_g(s)$ for the Dirichlet series of a class. For a nonidentity class $g$ in a group of size $h$,
$$V_g(s)=C_1(s)-C_g(s)=\frac1h\sum_\chi (1-\Re\chi(g))L_\chi(s).$$
Here character orthogonality averages $g$ and its inverse. The weights are nonnegative and sum to 1. The trivial term vanishes. At the eight prime magnitudes $d\equiv7\bmod 8$ of this panel the class group has odd order, checked by reduced forms, so every surviving character is nonreal. For example, an ambiguous reduced form other than the identity would factor the prime discriminant through $a(4c-a)$ or $(2a-b)(2a+b)$.

Use $g=[2,1,(d+1)/8]$ and abbreviate the resulting packet by $V_d$. At $d=65543,65647$ the last coefficients of the forms are 8193 and 8206. Below 8193 the two forms represent precisely the same $2x^2$ on $y=0$. At 8193 the first has $(0,\pm1)$ and no other representatives by completing the square. The other has none. The principal terms are equal. Thus $V_{65543}$ and $V_{65647}$ agree through 8192 and give $-1,0$ at 8193. No ordinary prefix procedure can recover their field shares through 8192, even with infinite precision. With a two-template promise, a single coefficient at 8193 suffices. A raw value samples the whole series.

## 4. A uniform obstruction to all short right-side queries

Write $s=5/4+it$, $|t|\le10$. For the same packets, Poisson summation in the first form coordinate gives
$$ V_d(s)=(1-2^{-s})\zeta(2s)+K(s)d^{1/2-s}+R_d(s), $$
$$ K(s)=2^{2s-1}\sqrt\pi\,\Gamma(s-1/2)\zeta(2s-1)(1-2^{s-1})/\Gamma(s). $$
Indeed let $y=\sqrt d/(2a)$ and $x=b/(2a)$. In the half Epstein series $a^{-s}\sum'|m+(x+iy)n|^{-2s}/2$ the row $n=0$ gives $a^{-s}\zeta(2s)$. The zero frequency of the remaining rows contributes $a^{-s}y^{1-2s}\sqrt\pi\,\Gamma(s-1/2)\zeta(2s-1)/\Gamma(s)$. Subtract at $a=1,2$. The nonconstant contribution of each form in this [Fourier expansion](https://www.mdpi.com/2227-7390/11/4/917) is
$$\frac{4\pi^s a^{-s} y^{1/2-s}}{\Gamma(s)}
 \sum_{k\ge1} k^{s-1/2}\sigma_{1-2s}(k)\cos(2\pi kx) K_{s-1/2}(2\pi ky),$$
where $\sigma_z(k)=\sum_{r\mid k}r^z$.

The [beta integral](https://dlmf.nist.gov/5.12#E1) bounds $\sqrt\pi|\Gamma(s-1/2)/\Gamma(s)|$ by $B(3/4,1/2)\le\pi$. Thus $|K|<60$. For $u\ge2\pi\cdot63$, the [cosh integral](https://dlmf.nist.gov/10.32#E9) gives
$$ |K_{\nu+it}(u)|\le \sqrt{\frac{\pi}{2u}}\exp(-u+\nu^2/(2u))<e^{-u},\qquad \nu=3/4 $$
by $\cosh v\ge1+v^2/2$ and Gaussian integration. The Euler product for the gamma ratio gives
$\Gamma(\sigma)/|\Gamma(\sigma+it)|=\prod_{j\ge0}(1+t^2/(\sigma+j)^2)^{1/2}\le(\sinh(\pi |t|)/(\pi |t|))^{1/2}\le e^{\pi |t|/2}$, with the continuous value at zero. Also $\Gamma(5/4)\ge\int_1^2 e^{-2}\,du>1/8$. Now $y>63$, $|\sigma_{1-2s}(k)|\le3$ and $k^{3/4}\le k$. Summing $\sum k e^{-2\pi\cdot63 k}$ bounds both forms together by $|R_d|<10^{-150}$.

Take **any five** of the eight eligible magnitudes and put
$$ b_i=\frac1{\prod_{j\ne i}(d_i-d_j)},\qquad P=\sum_{b_i>0}b_i,\qquad v_i=b_i/P. $$
Lagrange interpolation gives $\sum b_i p(d_i)=[X^4]p$ for every polynomial of degree at most four. In particular the positive and negative parts of $v$ give disjoint probability measures and match the first four moments of orders zero to three. The rescaled Chebyshev polynomial $T_4$ has supremum one on an interval of width $W$ and leading coefficient $128/W^4$, so $2P\ge128/W^4$.

For complex $f(d)=d^{1/2-s}$, rotate $\sum b_i f(d_i)$ onto the positive real axis and take the real part of the rotated function. Subtract its degree-four interpolant and apply Rolle four times. Hence $|\sum b_i f(d_i)|\le\max|f^{(4)}|/24$. Each of the four factors in the derivative has modulus below 10.7. Using conservatively $W=255$ and $d\ge65281$ gives
$$\left|\sum v_i V_{d_i}(s)\right|
 \le\frac{60\cdot255^4\cdot10.7^4}{1536\cdot65281^{19/4}}+10^{-149}
 <2.919\cdot10^{-11}.$$
This is smaller than even one noise radius. The midpoint function gives an admissible common answer at every allowed height. An adaptive strategy with the same private randomness follows the same history on either input. Even a continuum of such measurements cannot guarantee the correct support. This assumes bounded errors with no independence or averaging promise.

For independent point checks [short.py](short.py) also splits the theta integral at one, using [binary theta symmetry](../mirror/LAW.md) with $A_d=\sqrt d/(2\pi)$ and $u=n/A_d$. Each coefficient contributes
$$ a(n)\frac{u^{-s}\Gamma(s,u)+u^{s-1}\Gamma(1-s,u)}{A_d^s\Gamma(s)}. $$
The theta difference has no constant term. Using $|a(n)|\le n$, both integrals beyond $n=2700$ together cost at most $2\sum_{n>2700} n\int_1^\infty v e^{-nv/A_d}dv$ before normalization. Its geometric upper bound is below $10^{-19}$ after normalization. The two formulas agree to that allowance for both endpoints at four heights. Only the decoder's observation interface is restricted. The verification may use identities for the functions.

## 5. A positive result using a longer interval

Use $L=11(N+1)=135179$, spacing $h=1/40$, $J=12L/h=64885920$ and $t_j=jh$, $|j|\le J$. Let $\mu_j$ be the finite Gaussian weights proportional to $\exp(-t_j^2/(2L^2))$ with sum one. Obtain negative heights by conjugation and take the real part at zero. These operations preserve the promised sensor bound. Only $J+1$ raw values are needed. Define
$$ b_n=\Re\sum_j\mu_j F(\sigma+it_j)e^{it_j\log n},\quad 1\le n\le N. $$
The deployed observation model would use the noisy values and round $b_n$ to 44 fractional bits. The experiment evaluates the noiseless rounded values by enclosure.

### Finite height, sampling and the infinite tail

Let $K_h(\omega)=\sum_j\mu_j e^{it_j\omega}$. Without truncation, periodizing the Fourier transform of the Gaussian (or computing its Fourier series by integration) gives
$$ \frac{\sum_{\ell\in\mathbb Z} \exp[-L^2(\omega-80\pi\ell)^2/2]}
             {\sum_{\ell\in\mathbb Z} \exp[-L^2(80\pi\ell)^2/2]}. $$
The full unnormalized mass is at least $\sqrt{2\pi}L/h$ by the same identity at zero. Bound each omitted positive tail by the integral starting at $12L$ divided by $h$. Renormalizing costs at most twice the omitted fraction. On $|\omega|\le230$ the total departure from $\exp(-L^2\omega^2/2)$ is at most
$$ \frac{4e^{-72}}{12\sqrt{2\pi}}+
4 e^{-L^2(80\pi-230)^2/2}<10^{-30}. $$
For the second term, replicas on each side start at distance at least $80\pi-230$ and successive ratios are below $1/4$. Denominator replicas start at $80\pi$ and their first term is less than a quarter of that bound. The negative control replaces $h$ by $2\pi/\log2$, giving exactly the same sampled phase for $1,2,4,8$ at every grid index.

For any target $n\le N$ and $m\ne n$ through $e^{230}$, the frequency difference has magnitude at least $\log(1+1/N)\ge1/(N+1)$ and at most 230. The response is below $e^{-121/2}+10^{-30}<10^{-25}$. By the integral test $\zeta(5/4)^2\le25$, and the remaining tail obeys
$$ \sum_{m>e^{230}}\tau(m)m^{-5/4}
 \le e^{-230\cdot0.24}\zeta(1.01)^2\le101^2e^{-55.2}. $$
Thus $|b_n-a(n)n^{-5/4}|<2\cdot10^{-20}$ for each noiseless output including every alias. Absolute convergence justifies interchanging sums. [source.py](source.py) encloses each retained output in this interval and proves that it lies in one rounding cell. [verify.py](verify.py) compares rational fourth powers against the two cell boundaries independently. Zeros follow from the uniform bound directly.

### Why the common noise budget is small

Use the norm $\|v\|_\mu^2=\sum_j\mu_j|v_j|^2$. For the series through $e^{230}$ its squared norm is the quadratic form of the sampled kernel on the log frequencies. The $10^{-30}$ remainder costs at most $625\cdot10^{-30}$ by the absolute sum. The nonnegative Gaussian part has row sums bounded by
$$\sum_{m\ge1}e^{-L^2\log^2(m/n)/2}
 \le 1+\int_0^\infty e^{-L^2\log^2(x/n)/2}dx
 =1+\frac{n\sqrt{2\pi}}L e^{1/(2L^2)}\le1+6n/L.$$
The inequality follows by comparing the increasing and decreasing sides separately and reserving the peak. Apply $2|uv|\le |u|^2+|v|^2$ to each pair. At prime powers $(k+1)^2\le\binom{k+3}3$, so $\tau(n)^2\le d_4(n)$, whose series sums to $\zeta(s)^4$. It follows that
$$\|F\|_\mu
 \le\sqrt{\zeta(2.5)^4+6\zeta(1.5)^4/L+625\cdot10^{-30}}+101^2e^{-55.2}.$$
Use $\zeta(2.5)<1.4$ by the first three terms and a tail integral, and $\zeta(1.5)\le3$. This gives $\|\max(1,|F|)\|_\mu\le\sqrt{1+\|F\|_\mu^2}<9/4$.

The Gram matrix of just the first $N$ demodulation vectors has diagonal 1 and all other entries below $10^{-25}$ in modulus. Its norm is bounded by its maximum absolute row sum. The analysis operator therefore has norm at most $\sqrt{1+(N-1)10^{-25}}$. For **one common raw error** the complete rounded channel error vector $e$ satisfies
$$\boxed{\ \|e\|_2\le
 \sqrt{1+(N-1)10^{-25}}\,2^{-32}\,(9/4)
 +\sqrt{N}(2\cdot10^{-20}+2^{-45})<5.3\cdot10^{-10}\ }. $$
This is deterministic. Independence of phases, fields, noise or repeated queries is unnecessary. [window.py](window.py) checks the scalar inequalities with 192-bit balls.

## 6. From a channel certificate to a decision

Let $H_{dg,j}$ be 1 when $d=j$ and zero otherwise. Set $V_{nn}=(N/\max(n,N/8))^{5/4}$. [design.py](design.py) proposes the matrix
$$ B=\operatorname{round}_{40}\left[V^2 A(A^T V^2 A+2^{-26} I)^{-1}H\right]. $$
Rounding is to dyadics with 40 fractional bits. The solve can be inaccurate without invalidating the following test. Write $T=\operatorname{diag}(n^{5/4})$ and let $\tilde b$ be the noisy rounded observation. Estimate $W_j$ by rounding $B_j^T(q-T\tilde b)$ to 48 fractional bits. With $B_j$ column $j$, the error is at most
$$ \underbrace{\max_d\sum_{g\ne1}m_g |(A^T B-H)_{dg,j}|}_{R_j}
 +\underbrace{\|T B_j\|_2}_{G_j}\ 5.3\cdot10^{-10}+2^{-48}. $$
The first term uses the signed complement, the triangle inequality and $\sum_d W_d=1$. The second is Cauchy–Schwarz. Replacing $G_j$ by $\|TB_j\|_1$ gives a valid, more conservative budget if only separate channel bounds are used. It changes no measurement or decoded value.

The integer certificate records $2^{40}R_j$, an upward gain summary and the combined ceiling in units of $10^{-12}$ before the final $2^{-48}$ allowance. Each $n^{5/4}$ is rounded upward with 20 fractional bits. A second calculation counts both signs of all vectors in boxes from $2f(x,y)\ge ax^2+cy^2$, checks the residual sums and compares squared gains using upward bounds for $2^{40}n^{5/2}$. Both implementations check integer overflow. All 78 ceilings are at most $22925965\cdot10^{-12}$, so the full errors are below $22.926$ ppm.

The guarantee assumes evaluation of the stated linear functionals accurately enough to deliver the stipulated rounding bounds. Raw sensor error is included. A fast finite-precision implementation of the entire transform would need a separate numerical error allowance. The design neither proves the grid minimal nor supplies a practical streaming implementation.

## 7. Verification boundary

[FormalGen](kernel.json) checked the algebra of completing the square, positivity, the general below-threshold rule, the concrete prefix and separating witness, the signed sum identity given zero total, the finite weighted quadratic inequality, the real midpoint lemma and threshold decision. The complex midpoint follows by homogeneity of the norm. The Lean file does not formalize analytic number theory, the sampling norm, matrix enumeration or the full recovery theorem. The mathematical derivation, interval checks, discrete re-enumeration and kernel statements have different roles.
