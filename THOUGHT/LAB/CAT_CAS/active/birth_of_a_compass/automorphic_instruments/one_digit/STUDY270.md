# Study 270. Can you know a sign before you know the wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard

**Yes, within four specified windows of the odd Picard billiard.** A single bit leaves two possible waves. Both have the same sign at norm 10. They give opposite signs at norm 13. A second bit, taken from the same two log magnitudes, decides norm 13. The roles reverse if we keep only that second bit.

The important change from [269](STUDY269.md) is **existence**. Each interval here contains exactly one eigenvalue with a one-dimensional eigenspace. The two alternatives behind a one-bit reply are therefore realizable mathematical states. We can exhibit a question that survives the loss of identity and another that provably fails. This conclusion uses the analytic argument below together with computer-checked enclosures. We worked on the first four of the existing 76 seeds, with no new band.

![Two bits recover hidden Fourier signs from one contrast.](BITS270.png)

## The experiment

Enter **entropy is the boundary** as the [working rule](../../../../DIRECTION_LOCK.md#why). On this finite family, count distinguishable possibilities after erasing information. The Hartley uncertainty in wave identity goes from $\log_2 4=2$ bits to one to zero. The uncertainty in one chosen sign can already be zero at the middle step. We have assigned no thermal entropy and no probabilities.

The [plan](PLAN270.md) fixed the four windows, two complex sample points, two sign questions and the sign-only test before checking the boundary estimates. The archive had been studied before. The two sample points were selected in 269. The size cutoff and noise budget below were chosen on these four intervals. This is calibration, with no held-out population.

Write $W_{ab}=A_{ab}/A_{21}$ in the real sine convention below. The two targets refer to $(3,1)$ and $(3,2)$ with squared lengths 10 and 13. The latter is a Gaussian prime direction. Norm 10 is composite. Neither sign by itself gives the orientation of an individual Hecke branch.

The encoder takes two model-generated readings of the order-64 angular series and forms
$$
D=\log|G(7)|-\log|G(7+98.31i)|.
$$
The phase and the common multiplicative gain are hidden. Both magnitudes are bounded away from zero. A different gain at each site would need a separate error allowance.

| ID | Center $r_0$ | Enclosure of $D$ | $W_{31}$ | $W_{32}$ | Reply |
|---|---:|---:|---:|---:|:---:|
| 0 | 28.367412822 | [0.15475, 0.16264] | [−0.95470, −0.95291] | [0.25122, 0.25206] | 11 |
| 1 | 28.772202189 | [−0.25806, −0.23930] | [1.51057, 1.51651] | [1.10020, 1.10353] | 01 |
| 2 | 29.633606069 | [0.06780, 0.10671] | [−0.62678, −0.61817] | [−6.40348, −6.36151] | 10 |
| 3 | 30.054871445 | [−0.10407, −0.09550] | [0.56992, 0.57125] | [−0.30081, −0.29873] | 00 |

1. First bit equals one if $D>0$. Then $W_{31}<0$. Otherwise $W_{31}>0$.
2. Second bit equals one if $|D|>0.13073$. Then $W_{32}>0$. Otherwise $W_{32}<0$.

The [encoder](read270.py) picks the midpoint between the largest small magnitude, 0.10671, and the smallest large magnitude, 0.15475. Its threshold routine sees only the intervals of $D$. The sign correspondence is read from the separately enclosed Fourier rows. The reader knows this four-window catalogue and the code. Two bits price the **reply**. Acquisition costs two real log readings and the catalogue costs the computations below.

### Falsification and erasure

* With an error of at most 0.012 in **each** log reading, $D$ changes by at most 0.024. The minimum clearances before noise are 0.06780 and 0.02402. The second leaves a guaranteed margin of 0.00002. These are sufficient bounds. A larger error budget could still work on the actual values.
* [All 96 tests](read270.json) pass at the two endpoints of four intervals, three common shifts and four error corners. The interval argument covers the continuum between them. Subtraction and addition restore both borrowed 64-bit words exactly. This checks restoration for the tested inputs.
* Erase the size bit from reply 11. IDs 0 and 2 remain. Both have negative $W_{31}$ and their $W_{32}$ have opposite signs. Erase direction instead and IDs 0 and 1 remain with positive $W_{32}$ and opposite $W_{31}$. All four sign pairs occur. None of the 16 binary maps of these four states can preserve both signs. Two bits are minimal for exact recovery of the pair in this catalogue.
* **Membership costs information too.** The impossible difference $D=5$ also encodes as 11. The raw intervals reject it even with noise. The compressed reply alone accepts it as ID 0. Check consistency before compression or allow a rejection symbol. Even a consistent reading need not imply catalogue membership if the source is unknown.

## Why these are actual waves

### Geometry and reflection

Use the [Gaussian billiard of De Clerck, Hartnoll and Yang, equations 24 and 27–32](https://arxiv.org/pdf/2507.08788#page=8). In $\mathbb H^3$ with metric $(du^2+dv^2+dy^2)/y^2$ take
$$
0<v<u<1/2,\qquad y>\sqrt{1-u^2-v^2}.
$$
Impose Dirichlet conditions on every wall. The positive Laplacian has spectral parameter $\lambda=1+r^2$. Above height 1 a fixed horizontal triangle with zero boundary gives a Poincaré inequality on each slice. In $y>Y\ge1$ the $L^2$ mass is bounded by a constant times $Y^{-2}$ times the Dirichlet energy, since the volume and energy weights are $y^{-3}$ and $y^{-1}$. Rellich compactness on the truncated domain thus gives compact resolvent. The spectrum is discrete.

The walls are geodesic mirrors with dihedral angles $\pi/2,\pi/3,\pi/4$. The [Coxeter reflection theorem](https://arxiv.org/pdf/2109.06758#page=4) tiles the space. Extend an eigenfunction with the sign of each reflection. The orientation character makes the signs consistent. Zero traces give a locally Sobolev extension. Antisymmetrizing a compactly supported test function over the tiles meeting its support gives a zero-trace test on the chamber. This proves the weak eigen-equation across faces and edges, hence smoothness by interior elliptic regularity. The result has period one in each horizontal coordinate, is odd at the axes and under interchange, and satisfies $\psi(P)=-\psi(P/|P|^2)$ for $P=(u,v,y)$.

Put $m=a^2+b^2$, $q=2\pi\sqrt m$, $K^*_r(x)=e^{\pi r/2}K_{ir}(x)$ and
$$
f_{ab}=\sin(2\pi au)\sin(2\pi bv)-\sin(2\pi bu)\sin(2\pi av).
$$
Separation on the unit torus gives
$$
\psi=\sum_{a>b>0} A_{ab}\, y K^*_r(qy) f_{ab}.
$$
The growing solution is excluded by square integrability in the cusp. The mode ODE extends the same coefficients to every $y>0$. At high frequency, comparing with a fixed slice at $y=1$ using [large-argument decay](https://dlmf.nist.gov/10.40.E2) gives uniform exponential decay for $y\ge2$. The finitely many lower frequencies decay as well. By reflection $M=\sup|\psi|$ on the whole space equals the finite chamber supremum. On the full torus $\int f_{ab}^2=1/2$. On the triangle this equals $1/16$ by symmetry. Distinct modes are orthogonal there.

### Existence from a bounded defect on the entire floor

[Trial generation](trial270.py) proposes [rational data](trial270.json) for 111 modes of radius at most 18 at one rational $r$ near each seed. There is no accuracy assumption on the fitting routine. Each sum $U$ solves the interior equation exactly with $\lambda=1+r^2$ and vanishes on all vertical walls. For mode $(2,1)$ alone on the slab $r\le qy\le r+2$ above height one,
$$
\|U\|_2\ge K^*_r(r+2)\sqrt{\log(1+2/r)/16}.
$$
The decaying positive branch is positive and decreasing for $x\ge r$. Indeed in $t=\log x$ its equation is $w''=(e^{2t}-r^2)w$. Positivity and negative derivative at large $t$ propagate backwards to $\log r$.

The [wall check](wall270.py) bounds $\varepsilon=\sup |U(u,v,\sqrt{1-u^2-v^2})|$ on the whole square $[0,1/2]^2$.

* At the roots of the degree-96 Chebyshev polynomial in each variable, antisymmetry leaves 4,560 unequal pairs. Arb evaluates each radial function by Taylor expansion of degree 55 in height, at centers 0.725 through 0.975 in steps of 0.05. The first derivative is $-qe^{\pi r/2}\Re K_{1+ir}(qy)$. Subsequent coefficients use $y^2w''+yw'+(r^2-q^2y^2)w=0$. On disks of radius 0.25 the real part of height is at least 0.475. The [Bessel integral](https://dlmf.nist.gov/10.32.E9) and $\cosh t\ge1+t^2/2$ bound the scaled function by $10^{22}$. At distance at most 0.025 the Cauchy remainder is at most $10^{22}10^{-56}(10/9)$ per radial term.
* With one horizontal variable real and the other on the shifted Bernstein ellipse of parameter 3, the latter has absolute real part at most $2/3$ and absolute imaginary part at most $1/3$. The principal square root has real part at least $\sqrt{1-4/9-1/4}>0.55$ and modulus below 2. The sine growth $e^{q/3}$ is covered by the Bessel decay $e^{-0.55q}$. With coefficients bounded by 10 the single-variable analytic envelope is $B=10^{26}$.
* The [Chebyshev coefficient bound](https://people.maths.ox.ac.uk/trefethen/trefethen_sample.pdf#page=21) gives a degree-95 truncation error at most $B/3^{95}$. At the roots, orthogonality of the cosine transform and Cauchy–Schwarz bound the interpolation operator by $\sqrt{2N}<14$ for $N=96$ (the squared norm of the vector of cardinal weights is at most $(1+2(N-1))/N$). The tensor operator has norm at most $2N$. Split $1-I_u I_v=(1-I_u)+I_u(1-I_v)$, approximating one variable at a time. The full trace is bounded by $192$ times the nodal maximum plus $225B/3^{95}$. The worst bound is $4.938666\cdot10^{-12}$. Increasing the norm-10 coefficient by 0.1 produces a defect above $10^{-4}$ at a node for each trial.

For the spectral step, minimize Dirichlet energy in $U+H^1_0$ to obtain its harmonic lift $H$. Coercivity follows from compactness and the zero-trace Poincaré inequality. Clipping at $\pm\varepsilon$ preserves the class and cannot increase energy. This gives $|H|\le\varepsilon$ by uniqueness. Zero-trace differences can be cut off in the cusp with bounded hyperbolic gradient and vanishing tail norm. The triangle has area $1/8$ and $y\ge1/\sqrt2$, so volume is at most $1/8$. Use the conservative fee $h=\varepsilon/2\ge\|H\|_2$.

For the Dirichlet operator $A$, $V=U-H$ lies in its domain by the weak equation and $(A-\lambda)V=\lambda H$. Consequently
$$
\mathrm{dist}(\lambda,\mathrm{spec}(A))\le\lambda h/(\|U\|_2-h).
$$
This is a [boundary residual argument in the spirit of Moler and Payne](https://arxiv.org/pdf/1006.3592#page=2). Dividing by 54 safely converts these small errors to $r$ since $(2r-d)d>54d$ for the computed radii $0<d<1$. [Including the offset of each trial](wall270.json), the worst distance to an actual spectral parameter is at most $3.196419347\cdot10^{-9}$ from its seed. Each of the four $10^{-7}$ windows is therefore occupied.

### A uniform coefficient bound before normalization

[The second computation](field270.py) uses no trial coefficients. For any real eigenfunction in a window take $x=r_0-2$ and choose a separate height $y=x/(2\pi\sqrt m)$ for each Fourier projection. This step uses the reflected wave on **all** of upper half-space. On its unit torus, Cauchy–Schwarz gives $|A_{ab}|y|K^*_r(x)|\le\sqrt2 M$. Arb and the derivative bound below verify $x K^*_r(x)>4\sqrt2\pi$ throughout each window. Consequently
$$
|A_{ab}|\le \tfrac12\sqrt m\,M.
$$
No Hecke eigenvalue bound or lower bound on $|A_{21}|$ has been assumed. Projection at a single fixed height would lose this estimate at high frequency.

We use the bilateral [integral for $K$](https://dlmf.nist.gov/10.32.E9) shifted by $i(\pi/2-\alpha)$ with $0<\alpha<\pi/2$. Its integrand decays on the vertical closing segments. With $v=x\sin\alpha$ and $r<31$, integrate the Gaussian majorant from $\cosh t\ge1+t^2/2$. Differentiation with respect to $r$ after shifting costs the factor $\alpha+|t|$. Thus
$$
|K^*_r(x)|\le e^{31\alpha-v}\sqrt{\pi/(2v)},\qquad
|\partial_r K^*_r(x)|\le e^{31\alpha-v}\left(\alpha\sqrt{\pi/(2v)}+1/v\right).
$$
For the anchor use $\alpha=0.05$. Other bounds use the smallest valid allowance from a finite list of shifts. The envelopes multiplied by height are decreasing for $v>1/2$.

### Inversion forces a nonzero anchor

At heights 0.350, 0.405, 0.520 and 0.610 take 15 horizontal radii $0.041k$ and 16 angles $(2j+1)\pi/128$ beginning at $j=0$. Each point and its spherical inversion give an equation with right side zero. The 960 rows are constraints from the model, **not** additional readings of a hidden wave. Both heights are at least 0.35 and their sum is less than 4. Retain the 476 modes through radius 36. Let $C$ be the rounded matrix at the seed, $a$ the true coefficient vector and $e_i M$ the error allowance for row $i$.

For a target row $b$, choose any multipliers $w$ and write $p=(b-wC)_{21}$. The inequality used for every row is
$$
|ba-p A_{21}|\le M\left(
\sum_{j\ne(2,1)} |(b-wC)_j|\sqrt{m_j}/2+
\sum_i |w_i|e_i\right).
$$
External rounding of $b$ and its omitted tail are added separately. A floating solve proposes $w$, then the code converts to integers and checks the entire residual. Correctness needs no numerical condition estimate or optimality claim.

* For spatial tails group the octant points by $h=\lfloor\sqrt m\rfloor$. Eight disjoint unit squares up to edges per point lie in the annulus with radii $h-1/\sqrt2$ and $h+1+1/\sqrt2$. Its area is at most $8(2h+1)$, giving at most $2h+1$ modes. At $\alpha=1$, a paired row costs at most $4(2h+1)(h+1)e^{31-2\pi(0.35)h\sin1}$ per unit $M$ for each shell from 36 on. For a global chamber bound from 14 on use minimum height $1/\sqrt2$ and replace 4 by 1. In each case the ratio of consecutive majorants decreases, so the first ratio gives a geometric bound. Including the cutoff shell in full is conservative.
* Quantize each spatial factor and Bessel value at $Q=10^{13}$ with error below one tick each. For arguments above 105 the shifted bound permits a rounded value of zero. For integer factors $L,K$ charge $|L|+|K|+1$ in product ticks. Add the derivative fee over $10^{-7}$ using the enlarged spatial factor, then the omitted tail. Multipliers use scale $10^{13}$. Matrix products are exact integers and complex norms round up by integer square roots. The resulting inequality is independent of how the multipliers were found.

Apply it to the 65 coordinate rows through radius 14. Write the result as $|A_j-p_j A_{21}|\le e'_j M$. Bound each basis function by $B_j$, using $|f|\le2$ and the shifted estimate at the lowest height. Summing the wave gives
$$
M\le S|A_{21}|+T M,\qquad
S=\sum_j B_j |p_j|,\quad T=\sum_j B_j e'_j+\text{chamber tail}.
$$
[The enclosures](field270.json) give $T\le0.00354<1$. Since $M>0$, the anchor cannot vanish. We can now divide by it. The four upper bounds $R$ on $M/|A_{21}|$ are 20, 48, 109 and 25. This is where the earlier growth assumption drops out.

### Why each window contains only one wave up to scale

All normalized eigenfunctions in the same window approach the same reference sum with coefficients $p_j$ evaluated at the seed. Bound the difference by first leaving their true coefficients in place while moving the retained basis functions to the seed. The derivative estimate, $|A_j|\le M\sqrt{m_j}/2$ and the radius $10^{-7}$ charge at most $d_r M$ before normalization, with $d_r\le10^{-5}$. Replacing the retained coefficients by $p_j A_{21}$ and dropping the tail costs at most $T M$. The resulting uniform allowance after normalization is $E=R(T+d_r)$.

For a separate lower bound $L$ on the normalized $L^2$ norm take the contributions of modes 5 and 13. For each mode integrate on the slab $r_0-4\le x=qy\le r_0+4$, above height one. The squared norm contribution is the squared coefficient times $\int |K^*_r(x)|^2 dx/(16x)$. Orthogonality on every slice allows the two contributions to add even when the slabs overlap. [The norm checker](simple270.py) uses 800 intervals of length 0.01, subtracting derivative bounds for half a step and the spectral radius from the midpoint modulus before squaring the nonnegative lower bound. For $\alpha=0.1$ and $v\ge24\sin(0.1)>1$ the shifted integral gives
$$
|\partial_x K^*_r(x)|\le e^{3.1-v}\sqrt{\pi/(2(v-1))}
$$
by bounding the extra factor $|\cosh(t+i(\pi/2-\alpha))|\le\cosh t\le e^{t^2/2}$.

| ID | $L$ at least | $E$ at most | $2L-E$ at least |
|---|---:|---:|---:|
| 0 | 0.06651 | 0.02660 | 0.10642 |
| 1 | 0.09482 | 0.08208 | 0.10756 |
| 2 | 0.40108 | 0.38695 | 0.41521 |
| 3 | 0.06426 | 0.03350 | 0.09502 |

Two independent eigenwaves in a window could be chosen real and orthogonal, including in a repeated eigenspace. Normalizing both anchors preserves orthogonality, hence their distance would be at least $\sqrt2 L$. Closeness to the common sum gives distance at most $2E/\sqrt8$ by the volume bound. All four [strict inequalities](simple270.json) rule that out. This proves simplicity and isolation within each stated window. Nothing here counts eigenvalues between windows.

## Where infinity enters the readout

For $\theta_{ab}=\arg(a+ib)$ define
$$
C_m=\sum_{a^2+b^2=m,\ a>b>0} W_{ab}
  \frac{\sin(64\theta_{ab})}{\sin(64\theta_{21})},\qquad
G(s)=\sum_m C_m(m/5)^{-s/2}.
$$
Here $C_5=1$. The coefficient estimate gives absolute convergence for $\Re s>3$. This is the normalized odd angular channel of [269](STUDY269.md). The complex powers, phases and cancellations are evaluated **before** taking magnitudes.

### Why the angular series cannot terminate

One can derive the reflection law directly from the occupied windows. For a normalized wave, let $H(y)$ be the coefficient of $\rho^{64}\sin(64\varphi)$ in its horizontal Taylor expansion around $(u,v)=(0,0)$ in polar coordinates. Up to a fixed nonzero factor,
$$
H(y)=y\sum_m C_m (2\pi\sqrt m)^{64} K^*_r(2\pi\sqrt m\,y).
$$
Indeed the product of sines is a difference of two cosines of plane waves with angles $\pm\theta$. The top harmonic of their degree-64 terms contributes $\sin(64\theta)$. Swapping $a,b$ reverses that sine, so the subtraction doubles it. Exponential decay permits termwise differentiation on every compact positive height interval.

Spherical reflection sends $(\rho,\varphi,y)$ to $(\rho/(\rho^2+y^2),\varphi,y/(\rho^2+y^2))$. The angular frequency 64 cannot occur in lower Taylor degrees and the change of height is radial. At leading order this forces
$$
H(y)=-y^{-128}H(1/y),\qquad F(y)=y^{64}H(y)=-F(1/y).
$$
Decay of $F$ at infinity now implies rapid decay at zero. Hence the Mellin integral $\int_0^\infty F(y)y^{s-1}\,dy/y$ is entire and changes sign under $s\mapsto2-s$. For $\Re s>3$ the [Mellin transform of $K$](https://dlmf.nist.gov/10.43.E19) identifies it, up to a nonzero factor independent of $s$, with
$$
\pi^{-s}\Gamma\!\left(\frac{64+s+ir}{2}\right)
\Gamma\!\left(\frac{64+s-ir}{2}\right)5^{-s/2}G(s).
$$
This supplies the continuation of $G$. It forces $G(1)=0$. Moreover [the gamma poles](https://dlmf.nist.gov/5.2) force zeros at $s=-64\pm ir-2j$ for every integer $j\ge0$. A nonzero finite Dirichlet polynomial cannot have these zeros. Its largest nonzero norm would dominate all smaller norms as $\Re s\to-\infty$. Since $C_5=1$, **infinitely many grouped coefficients are nonzero**. This is an analytic consequence of reflection, independent of the threshold fit. No zero search was used to produce the bits.

### Enclosing the two samples

Apply the same inversion row check directly to the complex linear functional $G(s)$ on modes through radius 36. Allow two ticks of rounding per complex weight. Since $|\sin(64\theta_{21})|>0.98$, the omitted contribution at $\Re s=7$ per unit of $M/|A_{21}|$ is bounded by
$$
\frac{5^{7/2}}{2(0.98)}
\left(1+\frac{\delta}{36}\right)^6
\frac{\pi}{16(36-\delta)^4},\qquad \delta=1/\sqrt2 .
$$
Indeed the coefficient bound leaves a sum of inverse sixth powers of lengths. Integrate $|z|^{-6}$ over the eight reflected unit squares per point and then over the larger region outside radius $36-\delta$. The factor $(1+\delta/36)^6$ pays for moving from the center to the square. The rounded bound is 0.0000202817634 before multiplying by $R$.

The combined residual and tail times $R$ give a disk for each complex value. Both disks exclude zero in each window. If the resulting magnitude intervals are $[a,b]$ and $[c,d]$, enclose $D$ by $[\log(a/d),\log(b/c)]$, rounded outwards. These are genuine infinite-wave predictions under this model. No physical measurement was supplied. The odd angular combination does not by itself establish an Euler product for a single Hecke eigenbranch, reconstruct every prime weight, or identify a black hole.

## What can be reused

The transferable procedure is to check that the allowed set is occupied, bound everything that can enter a measurement, then ask which answers stay constant when the observation is coarsened. The number 0.13073 is local to this calibration. A clean follow-up would freeze both rules and use the next already archived windows without changing the threshold. A fifth occupied window with the same code and a different sign would refute transfer while leaving the four-window theorem intact.

### Replay and scope

Run in this directory with the Lab environment, managed disk Scratch, python-flint 0.9.0, NumPy 2.5.1, FormalGen and Lean 4.35.0. The trial data are inputs to the enclosure check. Regenerating the numerical proposals is unnecessary. Different numerical libraries might propose different multipliers. The checker re-evaluates their residuals and requires the recorded outward bounds.

~~~sh
bash ../compass_cpu.sh verify270.py --check
bash ../compass_cpu.sh plot270.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits270 --strict --verify-lean
~~~

[Six Lean lemmas](CompassContrast270.lean) cover integer bounds on common gain, errors, threshold stability, window inclusion and the final incompatibility inequality. [FormalGen](../precision_limits270/) links two error mechanisms with four exact transfers. [The replay](verify270.py) also checks the numerical enclosures using Arb and integer arithmetic. The analysis of the PDE, reflection, Mellin continuation and error majorants is a written argument outside Lean. [Four DeepSeek Flash reviews](delegate270.json) challenged the proposed approach, including the need for isolation and the danger of extracting high coefficients at fixed height. The coordinator checked and revised their suggestions.

Carrier: catalytic_tape
Geometry: four occupied spectral windows, two binary cuts and projections onto two hidden signs
Tape-native loop: borrow two signed words, subtract, reveal the two comparisons, add back and verify byte equality
Repro: bash ../compass_cpu.sh verify270.py --check
Hardware dependency: none
