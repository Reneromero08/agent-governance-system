# Field mass as a frequency of the reflected wave

[E14 report](REPORT.md) · [Plan](PLAN.md) · [Prime support lemma from E13](../extreme/LAW.md) · [Formal statements](Shift.lean)

## 1. Known scale, unknown constituents

Write $F(s)=\sum_i w_i L_i(s)$, with $w_i\ge0$, $\sum_i w_i=1$. Each $L_i$ is a normalized unramified nonreal ideal class character series of an imaginary quadratic maximal order with fundamental discriminant $-d_i$. Write $a_i(n)$ for its ordinary Dirichlet coefficients. At most $\tau(n)$ integral ideals have norm $n$, by considering each prime power. Thus $a_i(1)=1$ and $|a_i(n)|\le\tau(n)\le n$. The aggregate field mass is $W_d=\sum_{i:d_i=d}w_i$. Multiple modes at one field are welcome.

The [binary theta argument](../mirror/LAW.md#why-the-reflection-knows-the-field) supplies the common-sign functional equation. A reduced positive binary form with Gram determinant $d/4$ has a determinant-one rescaling whose inverse is a quarter turn of that rescaled matrix. Poisson summation followed by Mellin transformation gives the [Epstein reflection law](https://mathworld.wolfram.com/EpsteinZetaFunction.html). In the normalization here each completed series $(\sqrt d/(2\pi))^s\Gamma(s)L(s)$ agrees at $s$ and $1-s$. This continuation is the analytic input to the experiment.

For any public scale $D>0$ and $s=\sigma+it$, $\sigma>1$, define
$$
C_D(s)=(4\pi^2/D)^{s-1/2}\frac{\Gamma(1-s)}{\Gamma(s)},\qquad
Y_D(t)=C_D(s)F(1-s).
$$
Take sites where the correction is finite. Expansion on the convergent side gives
$$
Y_D(t)=\sum_i w_i\sum_{n\ge1}
  (d_i/D)^{\sigma-1/2}a_i(n)n^{-\sigma}
  e^{it\log(d_i/(Dn))}.
$$

The frequencies belong to ratios of discriminants and indices. Each leading frequency has the same amplitude within a field after removal of the known scale. For $\sigma>2$ the rest of each series is bounded by
$$
b_\sigma=2^{1-\sigma}(1+2/(\sigma-2)).
$$
This is the $n=2$ term of the majorant plus its integral from 2. It allows any higher coefficients obeying the same bounds. The actual packets do not have to terminate.

## 2. What a finite menu can guarantee

Let $|d-D|\le h<D$, $B=(1+h/D)^{\sigma-1/2}$, and $\epsilon=2^{-32}$. Each measured value at $1-s_j$ has absolute complex error at most $\epsilon\max(1,|F(1-s_j)|)$. Given $|C_D(s_j)|\le1$, the corrected response has measurement error at most $\epsilon\max(1,|Y_D(t_j)|)$. The leading field map consequently has a combined error **per complex sample** of at most
$$
e=B[b_\sigma+\epsilon(1+b_\sigma)].
$$
The bound also holds for each real coordinate. The implemented correction bound is checked by ball arithmetic at every candidate site. At $\sigma=28.5$ it also follows by the gamma recurrence, since the modulus of the gamma ratio equals the reciprocal product of $|u+it|$ for the 56 half-integers from $-27.5$ through $27.5$.

Make a real matrix $A$ by stacking the real and imaginary parts of $(d/D)^{s_j-1/2}$. For the proposed dyadic decoder $R$, let
$$
r_k=\max_d |(RA-I)_{kd}|,\qquad g_k=\sum_\ell |R_{k\ell}|.
$$
Then the unmodified decoded share, rounded with error at most $2^{-44}$, obeys
$$
|\widehat W_k-W_k|\le r_k+g_k e+2^{-44}.
$$
To see this, expand the error into $(RA-I)W$, the decoded sample error and the final quantization. The first is bounded by the maximum entry on each row because $W$ is a probability vector. There is no factor of 78. The second follows by the triangle inequality. The reader never clips negative estimates to zero.

The [design code](design.py) proposes a pseudoinverse in floating point, rounds its entries to multiples of $2^{-48}$, then evaluates the matrix identity and gains again using Arb. The guarantee depends on the checked matrix, not on numerical rank decisions made during search. The [second calculation](independent.py) recomputes the residual and cross-checks the input and output tapes. That calculation uses high precision and provides a numerical check, not a second formal interval library.

## 3. A guarantee without enumerating the fields

Take integer $D,h$ and $M=2h+1$. Consider **every integer** $d=D+k$, $-h\le k\le h$, assigning zero mass to invalid magnitudes. Use $t_j=2\pi D j/M$ for $j=-h,\ldots,h$. Conjugation supplies negative heights. There are $h+1$ actual sites. Absorb $(d/D)^{\sigma-1/2}$ into the unknowns. The leading matrix divided by $\sqrt M$ has entries
$$
M^{-1/2}\exp(2\pi i j(k+\delta_k)/M),\qquad
\delta_k=D\log(1+k/D)-k.
$$
Integrating the derivative of the displacement gives $|\delta_k|\le h^2/[2(D-h)]$. Subtract the unitary discrete Fourier matrix. Term $r\ge1$ of the difference is the Fourier matrix between two diagonal matrices with entries $(2\pi i j/M)^r/r!$ and $\delta_k^r$. Operator norms give
$$
\rho=\exp\!\left(\frac{\pi h^2}{2(D-h)}\right)-1
\quad\text{as an upper bound on the perturbation.}
$$
If $\rho<1$, every singular value is at least $1-\rho$. The normalized response error has Euclidean norm at most $e$ by the RMS bound. Hence every mass can be recovered, in exact inversion arithmetic, within
$$
\frac{e}{(1-\rho)(1-h/D)^{\sigma-1/2}}.
$$
At $(D,h)=(65536,127)$ this is at most **0.012478 ppm** for all 255 indices using 128 readings. The 40-site decoder exploits the public fundamental-discriminant restriction. The sufficient width condition comes from this Fourier comparison. It does not assert that wider bands are intrinsically impossible.

## 4. A lower bound on the other side

The three chosen endpoint and middle packets have $a(1)=1$ and $a(2)=0$. Their principal forms have no vector of norm two and the subtracted forms have minimum above two. On the entire line $\Re s=28.5$ the response of each such packet and any positive blend of them differs from 1 by at most
$$
3^{1-\sigma}(1+3/(\sigma-2))<8.5\cdot10^{-14}.
$$
This is less than half the absolute error floor. A service returning exactly 1 to every request is legal for all these packets, including the disjoint endpoints. It induces the same history for any adaptive reader with the same seed. For an endpoint share, any single reported number incurs error at least $1/2$ for one of the two pure endpoints. This includes every direct prime extractor fed only those readings. It says nothing adverse about lower $\sigma$, exact continuation, or access to unrounded coefficients.

## 5. Joining the prime and reflection measurements

**Post-freeze mathematical deduction.** Consider a finite upper bound $U$ on all field magnitudes and a specified target $T\le U$. No width condition is imposed. Use $D=T$ in §1. The infinite vertical mean selects the zero frequency if $d=nT$. This yields
$$
\lim_{H\to\infty}\frac1{2H}\int_{-H}^H Y_T(t)\,dt
=\sum_{i:d_i=k_i T}w_i k_i^{-1/2} a_i(k_i).
$$
Absolute convergence justifies taking the mean termwise. The contamination is independent of $\sigma$. Moving the line while keeping only that same frequency cannot repair it.

For $T=31$ the field $d=155$ contributes at $n=5$. Its four classes form a cyclic group of order four, since two are distinct inverses. The nonprincipal self-inverse form $(5,5,9)$ gives the ramified class above 5. Both nonreal characters send that class to $-1$. A mixture of weight $1/(1+\sqrt5)$ at 31 and $\sqrt5/(1+\sqrt5)$ at 155 has zero reflected mean at 31, the same as a pure packet at 23. Its true target mass is positive.

### One shifted frequency for an arbitrary finite bound

For every admissible **strict multiple** $d=kT>T$ choose a distinct rational prime $p_d>U$ principal at $T$ and inert at $d$. Such a prime exists. Containment $K_d\subseteq H_T$ would force $d\mid T$ by the [two discriminant towers](../extreme/LAW.md#3-why-a-finite-cover-exists), impossible in this direction. Apply [Chebotarev](https://math.mit.edu/classes/18.785/2019fa/LectureNotes28.pdf#page=6) to $H_TK_d$. We may reuse one prime across any multiples it excludes. Form the squarefree product $N$ of the chosen primes, with $r$ distinct factors. Use $N=1$ if there are no multiples.

Demodulate $Y_T(t)$ by $e^{it\log N}$. A persistent term now requires $dN=nT$. Since $(N,T)=1$, this requires $d=kT$ and $n=kN$. On every strict multiple the selected inert prime divides $kN$ to exponent one. There can be no ideal of that norm. At the target, each chosen prime contributes two principal ideals, so $a_i(N)=2^r$ for **every** target character. Hence
$$
\boxed{W_T=\frac{N^\sigma}{2^r}\lim_{H\to\infty}
\frac1{2H}\int_{-H}^H Y_T(t)e^{it\log N}\,dt.}
$$
This uses the arithmetic of the aliases themselves. Only strict multiples require witnesses. It is an exact projection for the supplied family, including real characters if their functional equation holds in the same normalization. The finite study used only nonreal characters.

For $T=31$ and $U=155$ there is just one strict fundamental multiple. The prime $227=13^2+13\cdot2+8\cdot2^2$ is principal for 31 and $(-155/227)=-1$. All classes at 155 are silent at $n=1135$. The target coefficient at $227$ is 2. But at $\sigma=28.5$ the unscaled signal is smaller than $2^{-222}$. The tested 32-bit error budget cannot certify recovery by this argument. Lower $\sigma$ reduces that cost while increasing the importance of other terms.

A single inert witness cannot always serve. For $T=31$, consider magnitudes $155,527,2635$ corresponding to factors $5,17,85$. On a prime principal for $T$ the three signs are $x,y,xy$, where $x=(5/p)$ and $y=(17/p)$. They cannot all be $-1$. All three fields admit nonreal characters, as the non-self-inverse reduced forms $(3,1,13)$, $(2,1,66)$ and $(7,5,95)$ show. This lower bound concerns killing every rival by inertness. [Exact arithmetic checks](transfer.json) cover these examples.

### What a finite observation would cost

For a concrete loose bound let $\sigma>1$ be nonintegral, $B_*=(U/T)^{\sigma-1/2}\zeta(\sigma)^2$. The absolute sum is at most $B_*$. For nonmatching integers $dN,nT$, $|\log(dN/(nT))|\ge1/(UN+1)$ by the gap between adjacent integers and $dN\le UN$. The finite mean gives a sinc factor bounded by $(UN+1)/H$ at every such frequency. The demodulated signal has derivative bounded by
$$
L=B_* \left(\log(UN)-2\zeta'(\sigma)/\zeta(\sigma)\right)
$$
using $\sum\tau(n)n^{-\sigma}=\zeta(\sigma)^2$ and $|\log(dN/(nT))|\le\log(UN)+\log n$. With $m$ equal midpoint samples, corrected error at most $\eta$ each and no other numerical losses, the error in the target share is bounded by
$$
\frac{N^\sigma}{2^r}\left(\frac{B_*(UN+1)}{H}+\frac{LH}{2m}+\eta\right).
$$
The first two terms can be made arbitrarily small with finite $H,m$. The third needs a suitably accurate instrument. This is an existence estimate with potentially severe costs. We did not run a wider-band trial or infer the observed narrow-band performance for a wider interval.

## 6. Same log-scale phase, different information loss

For an independent transfer, consider normalized [Planck radiation energy distributions](https://www.hyperphysics.phy-astr.gsu.edu/hbase/quantum/raddens.html) in units with density
$$
f_d(x)=\frac{x^3}{d^4\Gamma(4)\zeta(4)(e^{x/d}-1)},\qquad x>0.
$$
Here $d$ is a temperature scale. Mixing weights refer to normalized energy laws. The [Mellin integral](https://dlmf.nist.gov/25.5#E1) gives
$$
\int x^{it}f_d(x)dx=d^{it}\frac{\Gamma(4+it)\zeta(4+it)}{\Gamma(4)\zeta(4)}.
$$
The leading log phase is identical apart from a known scale. The multiplier tends rapidly to zero. With exact data we could divide it out because neither factor vanishes on this line.

Give scales $D,\ldots,D+4$ masses $(1,0,6,0,1)/8$ versus $(0,4,0,4,0)/8$. They have disjoint supports, and their mean readings differ by the fourth finite difference divided by eight. Repeated integration of the derivative on four unit intervals bounds the scale factor difference by $D^{-4}\prod_{j=0}^3|it-j|/8$. Use $|it-j|\le|4+j+it|$, the gamma recurrence, $|\Gamma(8+it)|\le\Gamma(8)$ and $|\zeta(4+it)|\le\zeta(4)$. **At every height** the complex separation is at most $105/D^4$. In order $r$ the corresponding bound is $\Gamma(4+r)/(2^{r-1}\Gamma(4)D^r)$.

**Stronger consequence after the design was fixed.** Expand the density as a positive sum of gamma densities of shape 4, scale $d/k$, weights $k^{-4}/\zeta(4)$. For each, differentiating in $d$ four times multiplies that density by $d^{-4}P_4(kx/d)$ where
$$
P_0=1,\quad P_{r+1}(u)=(u-4-r)P_r(u)-uP'_r(u).
$$
For $U_0$ gamma with shape 4 and unit scale, direct moments give $\mathbb E[P_4(U_0)^2]=20160$. Integrating absolute values, Cauchy–Schwarz and the same four unit intervals show that the $L^1$ distance of the two mixture densities is at most $\sqrt{315}/D^4$ (apply the derivative bound to each gamma term before summation). Consequently every linear average of a function bounded in modulus by one has at most this separation, about $9.62\cdot10^{-19}$ at $D=65536$. A common reply is legal at the frozen absolute error floor. This does not rule out higher precision, independent photon samples with statistical averaging, or unbounded observables with a different cost model.

## 7. Proof boundary

The [Lean file](Shift.lean) checks the integer frequency restriction, conditional elimination, the 227 arithmetic identity, the sign obstruction, row bounds, aggregation of error terms, the common-answer condition and the thermal numerical inequality. It does not formalize class field theory, Fourier analysis, the Planck density, library interval arithmetic or the program-to-theorem link. The analytic derivations and the computational audits have separate evidentiary status. No research priority is claimed.
