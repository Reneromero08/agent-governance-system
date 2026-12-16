# Study 271. Can a different measurement rescue a sign that no decoder can see?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify271.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test two frozen sign rules and derive a frequency selection law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: transfer on the archived odd Picard windows only
OFF-FRAME: resolves signs against existing fitted data and bounded wave families

**Yes, within the eight tested infinite-wave windows.** Waves 8 and 11 have opposite norm-13 signs. Under the noise and gain allowances they can send the same two real numbers to the original receiver. Even an arbitrarily powerful decoder must then fail on at least one of them. The Compass selected another angular order that separates every pair with different target signs in those eight windows, using the same two points on the complex plane.

**The more general result is a pair of limits.** We can make one Fourier mode return to its initial phase and read the other against the reference. After rescaling, two such log differences converge to the two hidden coefficients for every normalized series satisfying the growth condition below. The times come from the norms 10 and 13. How far to move right for a reliable finite test depends on the wave and the precision.

![Two waves can give the same order-64 reading and separate at order 8.](SIGNS271.png)

## What transferred from the four calibration windows?

The [plan](PLAN271.md) was committed at 4d042deb4. We kept the original two sites $7$ and $7+98.31i$, angular order 64, cutoff 0.13073 and independent bounded errors of at most 0.012 per natural log. The sign of the difference predicts the **opposite** sign at $(3,1)$, norm 10. Its magnitude above the cutoff predicts a positive sign at $(3,2)$, norm 13. The two coefficients are real and normalized by the $(2,1)$ coefficient. Norm 13 is prime, while norm 10 is composite.

The 72 fits are the remaining IDs 4 through 75 of the same archive. They were outside the four-window calibration and have appeared in earlier research. There were no new bands or physical observations. Separate the [radius-68 fit results](grade271.json) from the eight wave proofs.

| Frozen question | Correct with zero added error | Guaranteed correct at ±0.012 | Forced wrong | Unresolved |
|---|---:|---:|---:|---:|
| Norm 10 | 72 | 67 | 0 | 5 |
| Norm 13 | 39 | 32 | 28 | 12 |
| Both signs | 39 | 30 | 28 | 14 |

Every one of the four old replies contains both norm-13 signs. On these fits the best possible reassignment of meanings to the four replies scores only **40/72** for the sign pair, even with full hindsight and zero additional error. We checked all $4^4=256$ assignments and independently summed the largest class in each row. The corresponding counts are 6, 14, 8 and 12. The size bit has no deterministic guarantee of the norm-13 sign across the archive.

The numerical cross-check [reconstructed all 72 spatial rows](trials271.json) at radius 23. The signs of both leading angular contributions agree after accounting for their angular factors. The largest absolute change in the original difference between the two representations is below 0.000005133. The frozen scores are unchanged. [The spectral fits](arcs271.json) are numerical models even when their arithmetic is enclosed rigorously. The two reconstructions are based on related data.

## What geometry did we lose?

Enter **entropy is the boundary** as the [working rule](../../../../DIRECTION_LOCK.md#why). A sign is knowable from a reply precisely when at least one admissible state gives it and all admissible states giving it agree on the sign. A single counterexample can be decisive. The uncertainty here is a set of possibilities, with no probability prior.

For a true log difference $d$ the observed difference can be any $z\in[d-2p,d+2p]$ with $p=0.012$. An unknown gain adds a common shift to both logs. Given raw logs $a,b$ with $d=a-b$, choose the gain shift $-(a+b)/2$ and errors $(z-d)/2,(d-z)/2$. Both readings then become $(z/2,-z/2)$. The shift may differ between candidate worlds. Consequently, a common $z$ is an equality of **entire possible raw observations** under this model.

For the [eight occupied windows](tight271.json), the original pair admits these witnesses, even allowing the full enclosure uncertainty in the true centers.

| IDs | Common $z$ | Norm-10 signs | Norm-13 signs |
|---|---:|:---:|:---:|
| 5, 7 | +0.027166216992 | −, − | +, − |
| 8, 11 | −0.089350709227 | +, + | +, − |

IDs 6 and 10 remain a possible conflict under outer bounds. The enclosures do not prove a common point for every allowed center there. The proof for IDs 8 and 11 already rules out a universal decoder at the old sites with this noise and unknown gain.

### What the Compass chose on its own

We supplied a menu of nine pairs, using three angular-order and real-part settings, each with the reference and one of three imaginary times. The [controller](compass271.py) uses the catalogue of calibrated wave enclosures and signs. It computes the smallest interval gap between any two states with **different required answers**. A gap greater than $4p$ guarantees separation. It chooses the pair that maximizes this minimum. States sharing both signs may remain indistinguishable.

| Order and real part | Conflicting pairs at 98.31 | At 13.15146… | At 18.12944… |
|---|---:|---:|---:|
| 64 at 7 | 3 | 4 | 23 |
| 8 at 7 | **0** | 5 | 7 |
| 8 at 14 | 22 | 23 | 23 |

These counts flag every unexcluded conflict. An outer interval overlap alone can be inconclusive. The chosen order-8 difference at 98.31 has minimum separation **0.060173041968** between unlike answers. The nearest pair is IDs 4 and 8. After subtracting 0.048 for two worlds, the remaining gap is 0.012173041968. The decoder uses six disjoint accepted regions, with a rejection option outside them. It resolves both signs at all eight windows. The extrema and 128 tape checks include two arbitrary common shifts and all four error corners. The [borrowed words](compass271.json) undergo a subtraction, a decision and reverse addition with digest and byte checks. This is an engineering restoration check.

**The table is local.** Applying the unchanged eight-window reader to the other 64 numerical fits at zero added noise gave 16 correct answers, 13 wrong answers and 35 refusals. It cannot establish catalogue membership. Merely substituting order 8 into the old sign and size decoder scored 29/72. The physical comparison and its decoding rule both matter.

### A third reading can challenge a false match

A [Compass handoff](../../../../../_refactor/handoffs/COMPASS-20261216003222.md) suggested testing a calibrated law at an extra phase. This is a post-run diagnostic. Keep the eight-window table, take the other 64 numerical waves with zero additional error, and check whether a proposed match allows **one common reference error** across all observed differences. For prediction interval $[a_i,b_i]$ and observation $z_i$, intersect $[-p,p]$ with all $[z_i-b_i-p,z_i-a_i+p]$. Reject a match when that intersection is empty. The [challenge replay](challenge271.py) uses the existing order-8 readings at real part 7 and charges each additional log. Its [results](challenge271.json) separate mistakes from refusals.

| Readings including the reference | Correct | Wrong | Refused | Wrong IDs left |
|---|---:|---:|---:|---|
| Original two at order 8 | 16 | 13 | 35 | 13 IDs |
| Add the norm-13 comparison | 8 | 1 | 55 | 56 |
| Add the norm-10 comparison | 6 | 1 | 57 | 69 |
| Add both | 4 | 0 | 60 | None |

Each individual challenge catches 12 of the 13 mistakes. They miss **different** waves. Taking both avoids wrong releases on this panel by refusing 60 of 64 cases, including 12 previously correct answers. All 1,024 in-family endpoint and noise corners of the four-reading test retain the correct signs. The 64 outsiders remain outside the stated family even if their readings happen to match.

## The invariant behind a better measurement

Let $\theta_{ab}=\arg(a+ib)$, $m=a^2+b^2$, $\rho_m=m/5$ and $W_{21}=1$. Use the [Gaussian Dirichlet billiard](https://arxiv.org/pdf/2507.08788#page=8) and the odd angular convention of [Study 270](STUDY270.md).

$$
G_k(s)=\sum_{a>b>0} W_{ab}\,
\frac{\sin(k\theta_{ab})}{\sin(k\theta_{21})}\,\rho_m^{-s/2},
\qquad
D_k(\sigma,t)=\log|G_k(\sigma)|-\log|G_k(\sigma+it)|.
$$

The angular coefficients of $(3,1)$ and $(3,2)$ will be called $c_{10}$ and $c_{13}$, including their $W$ factors. There is just one direction for each in this octant. A common multiplicative gain cancels in $D_k$. The absolute value is taken **after** the complex sum.

Since $(2+i)(3+i)=5(1+i)$, $\theta_{31}=\pi/4-\theta_{21}$. For $k=4n$, the angular factor on norm 10 is exactly $(-1)^{n+1}$. Orders 64 and 8 both give $c_{10}=-W_{31}$. Exact Gaussian powers give $c_{13}\simeq0.06789335 W_{32}$ at order 64, but **$c_{13}=(53125/28561) W_{32}$** at order 8. The switch multiplies the weight of norm 13 by about 27.4 while preserving the factor on norm 10. This is an angular identity for every wave.

### Two fixed returns give coefficient limits

To read target $j\in\{10,13\}$, let $l$ denote the other norm. Fix any positive integer $n$ and put
$$
t_j=\frac{4\pi n}{\log\rho_l},\qquad
\phi_j=\tfrac12t_j\log\rho_j,\qquad \lambda_j=1-\cos\phi_j.
$$
Then the nuisance phase is exactly one. The target cannot also return, since a positive power of 2 cannot equal a positive power of $13/5$. Thus $\lambda_j>0$.

For either order and any fixed real coefficient series with $|W_{ab}|\le R\sqrt m/2$ for finite $R$, we obtain
$$
\boxed{\displaystyle
\lim_{\sigma\to+\infty}
\frac{\rho_j^{\sigma/2}D_k(\sigma,t_j)}{\lambda_j}=c_j.}
$$

**Proof.** Put $A=1+c_l\rho_l^{-\sigma/2}$ and $x=c_j\rho_j^{-\sigma/2}$. The two complex values have the forms $A+x+E_0$ and $A+xe^{-i\phi_j}+E_t$. The next possible norm is 17. Absolute convergence at 7 bounds both remainders by a constant times $(5/17)^{(\sigma-7)/2}$ for $\sigma\ge7$. The squared magnitude difference for the three leading terms is exactly $2Ax\lambda_j$. The term $x^2$ cancels. The tails add $o(\rho_j^{-\sigma/2})$. As both squared magnitudes approach one, the mean value theorem for half the log gives the claimed limit. This includes a zero coefficient, for which no nonzero sign is promised. The nuisance term remains in the shared baseline $A$ at finite $\sigma$.

One fixed pair of times per question suffices in this limit. A finite measurement at fixed accuracy cannot implement the limit indefinitely. The useful signal shrinks like $\rho_j^{-\sigma/2}$. Any extrapolation must charge the increasing precision.

### Choosing the returns

The predeclared first returns use $n=1$ and three magnitudes, one common reference plus two additional sites. Read the opposite of the first contrast sign for norm 10, and the second sign for norm 13. For the exploratory later returns, [the search](returns271.py) only uses frequencies, angular factors and the bound proportional to $\sqrt m$. It runs before loading any wave coefficients. The design choice itself came **after** inspecting the first comparison. It minimizes the following interference score at order 8 and $\sigma=7$ over the returns inside the Study 260 imaginary range $0<t\le8907.93$.

$$
\frac{\sum_{17\le m\le23^2}\sqrt m\, |b_{ab}|\,|1-e^{-it\log\rho_m/2}|}
{|b_j|\,\lambda_j},
\qquad b_{ab}=\frac{\sin(8\theta_{ab})}{\sin(8\theta_{21})}\rho_m^{-7/2}.
$$

The sum counts directions. This is a design score for the retained amplitudes. It does not certify the log difference. A separate comparison with every competing score checks the minimizer using ball arithmetic. The selected points are new evaluations off the old grid. We charge the larger imaginary range and assume exact times.

| Target | Returns tested | Chosen multiple $n$ | Imaginary time | Target $1-\cos\phi$ | Norm-17 $1-\cos\phi$ |
|---|---:|---:|---:|---:|---:|
| 10 | 677 | 570 | 7496.332239… | 1.99780 | 0.01768 |
| 13 | 491 | 115 | 2084.885665… | 1.98363 | 0.02618 |

The nuisance returns, the target nearly reverses, and the first omitted frequency moves relatively little. The same choice applies to every wave. A later return may be harder to implement or time accurately.

| Both signs, 72 numerical fits | Log readings | Correct at zero added noise | Guaranteed at ±0.012 | Forced wrong | Unresolved |
|---|---:|---:|---:|---:|---:|
| Original order 64 | 2 | 39 | 30 | 28 | 14 |
| Original decoder, order 8 | 2 | 29 | 25 | 41 | 6 |
| First returns, order 64 | 3 | 57 | 3 | 0 | 69 |
| First returns, order 8 | 3 | 63 | 52 | 5 | 15 |
| First returns, order 8 at $\sigma=14$ | 3 | 72 | 0 | 0 | 72 |
| Later returns, order 8 at $\sigma=7$ | 3 | **72** | **62** | **0** | **10** |

The comparison uses the radius-68 archived angular fits for order 64 and radius-23 reconstructed spatial rows for order 8. Both order-64 counts also reproduce from radius 23. At real parts 7, 10, 14, 20, 28, 40, 56 and 80, the first order-8 returns give 63, 67, 72, 72, 72, 72, 72 and 72 correct pairs without added error. We did not optimize real part continuously.

The all-fit margin gives a sufficient per-log error **strictly below 0.0012873272545** for the later returns. The analogous first-return bound at 14 is about $5.96916\cdot10^{-6}$. The later design buys about **216 times** the tolerance by this measure. The ten later-return cases still lacking a guarantee at 0.012 are IDs 4, 5, 10, 20, 24, 37, 53, 62, 69 and 75. Unresolved does not mean an actual error occurred. The [grader](grade271.py) handles the shared reference error jointly. Each desired positive difference with bounds $[a,b]$ needs reference error $u>-b-p$ for feasibility. A nonpositive one needs $u\le-a+p$. Intersect with $[-p,p]$ and preserve ties under the strict comparisons. These are outer possibilities when the input intervals are enclosures.

### A finite guarantee independent of wave identity

[The class calculation](invariant271.py) asks for $R\le75$ and both $|W_{31}|,|W_{32}|\ge1/50$. We picked these round bounds from the eight enclosures. The formula applies to any real normalized series obeying them. There is no assumption that a nonzero coefficient has magnitude at least one.

Let $B$ bound $|A-1|$, let $L\le|x|\le X$ and let $F$ bound each tail, using the absolute sum at 7 and scaling it by $(5/17)^{(\sigma-7)/2}$. The bounds use only the coefficient caps, the target lower bound, and the known angular factors. When $B+X+F<1$, both magnitudes are nonzero and $A>0$. The squared magnitude difference has the sign of $x$ if
$$
g=2(1-B)L\lambda_j-4(1+B+X)F-2F^2>0.
$$
This follows by expanding the two squared magnitudes. The mean value theorem then gives a sufficient per-log error $p<g/[4(1+B+X+F)^2]$. For the first order-8 returns, the first integer real parts passing this conservative test from 7 upward are 42 and 75 respectively. At 75, **$p<5.21\cdot10^{-19}$** suffices for both. This deliberately broad guarantee is expensive. It is neither an optimum nor a lower bound on physical precision.

## Independent full-wave checks

Use [the existence and simplicity argument in Study 270](STUDY270.md) on the first eight additional windows, IDs 4 through 11 in order. None were selected by success. The following are the numerical changes and proof details needed for replay.

1. **Occupancy.** [The wall checker](wall271.py) takes the first 111 modes through radius 18 from the rational trials. For $r<35$ use $10^{25}$ in the Taylor remainder and $10^{29}$ in the Bernstein estimate. The grid, radius, corners and lifting argument remain the same. [Every window is occupied](wall271.json) with the distance to the seed bounded by $2.199\cdot10^{-9}$ or less, inside $10^{-7}$. All eight damaged trials fail a nodal check.
2. **Normalization.** [Full inversion](field271.py) replaces 31 by 35 in the shifted [Bessel integral bounds](https://dlmf.nist.gov/10.32.E9) and covers the entire spectral radius. The old proof that the anchor cannot vanish gives $M/|A_{21}|\le R$ with $R$ at most 71 across these eight. The gas remainder uses the actual angular denominator and the extra factor $(\sqrt5/36)^{\sigma-7}$. No Euler product or Hecke growth hypothesis enters.
3. **Joint spectral uncertainty.** All rows use the same unknown spectral parameter. [Interpolate the two endpoint matrices](tight271.py) with one common weight. For $v=x\sin\alpha$ and $\alpha=0.05$, the second derivative of the scaled kernel is bounded by
$$
e^{35\alpha-v}\left[(\alpha^2+1/v)\sqrt{\pi/(2v)}+2\alpha/v\right]
$$
by integrating $(\alpha+|t|)^2$ against the shifted Gaussian. At the least spatial argument $2\pi\sqrt5(0.35)$ this costs less than four kernel ticks at $Q=10^{13}$ after multiplying by $(10^{-7})^2/2$. Add that interpolation allowance to the rounding and tail costs. Use one set of integer multipliers at both endpoints. At each endpoint, for residual row $b-wC$ and coefficient box with center $c$ and radii $d$, take $(b-wC)c$ plus or minus $\sum_j |(b-wC)_j|d_j$ and the paid errors. The hull covers all convex interpolations. Intersect three times with the previous coordinate boxes. This is valid by induction even if the floating solve is inaccurate. The smallest orthogonality slack $2L-E$ in the [simplicity check](tight271.json) exceeds 0.0946. Thus there is exactly one independent eigenwave in each window.
4. **A shared energy bound for higher modes.** Instead of charging every coefficient its own maximum simultaneously, [use one common height per shell](energy271.py). For $h\le\sqrt m<h+1$, $h\ge14$, take $y=(r_0-3.5)/(2\pi h)$. The arguments $x=2\pi\sqrt m\,y$ then lie in a common interval of length below 2.4. The code covers it by 120 cells, paying both derivative bounds over the cell halfwidth and spectral radius. It checks $0.56\,xK_r^*(x)>2\pi\sqrt2$. Since the spatial sine functions are orthogonal on the unit torus with squared norm $1/2$, the sum of their squared projections is at most the squared field supremum. Consequently
$$
\sum_{\text{shell}} |W_{ab}|^2/m\le(0.56R)^2.
$$
Use Cauchy–Schwarz with $\sqrt{\sum m|b-wC|^2}$ on that shell, taking the tighter of this bound and the individual caps. From shell 36 on, at most $2h+1$ directions per shell give a sum bounded by
$$
\frac{0.56R\,5^{7/2}}{|\sin(8\theta_{21})|}\sqrt{2+1/36}\,\frac{2}{9\cdot35^{9/2}}.
$$
The [first estimate](energy271.json) used $r_0-2$ and 0.8. It left the late norm-13 result on ID 4 open. Moving the height toward the Bessel maximum [settled that interval](shell271.json) with lower endpoint 0.000442696216. No observation changed. The original first return for the same target instead has a strictly negative interval, despite positive $W_{32}$.

| Eight infinite waves | Both nominal signs certified | Both signs certified at ±0.012 | Forced wrong at ±0.012 |
|---|---:|---:|---:|
| Frozen 270 | 5 | 5 | 3 |
| First returns at 7 | 7 | 4 | 0 |
| First returns at 14 | 8 | 0 | 0 |
| Later returns at 7 | 8 | 5 | 0 |
| Catalogue decoder chosen on these eight | 8 | 8 | 0 |

The catalogue row uses the known family and the other rows use fixed signs of comparisons. Do not extend the eight existence proofs to the other 64 numerical cases. These are mathematical wave predictions in the billiard model. The order channels have no asserted individual Euler product. No physical black-hole observation is involved.

## Replay

Run from this directory with the Study 270 environment, python-flint 0.9.0, NumPy 2.5.1, Lean 4.35.0, FormalGen and a managed disk Scratch payload. The sealed rational trial rows are inputs. Reproducing the proposal solver itself is optional. The full check rebuilds the wall, inversion and shell estimates and finite scores. Without the full flag the verifier checks grading, the catalogue reader, the class bound and the two linked receipts against the pinned enclosures.

~~~sh
bash ../compass_cpu.sh verify271.py --check --full
bash ../compass_cpu.sh challenge271.py --check
bash ../compass_cpu.sh plot271.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits271 --strict --verify-lean
~~~

[Seven Lean lemmas](CompassContrast271.lean) handle integer error widths, common gain, equal observations using doubled units, contradictory answers, strict separation and consensus. [FormalGen](../precision_limits271/) checks four exact transfers and two linked receipts. The analysis and the limit above are written proofs. Arb and integer residuals supply the numerical bounds. [Four independent OpenCode reviews](delegate271.json) informed the design. We rejected an assumption that every nonzero coefficient has magnitude at least one and the claim that changing a decoder cannot improve accuracy. A mixed reply still defeats every deterministic decoder on some member.

Carrier: catalytic_tape
Geometry: signed coefficient projections of complex angular channels
Tape-native loop: subtract the two log readings in borrowed words, extract, reverse and check exact restoration
Repro: bash ../compass_cpu.sh verify271.py --check
Hardware dependency: none
