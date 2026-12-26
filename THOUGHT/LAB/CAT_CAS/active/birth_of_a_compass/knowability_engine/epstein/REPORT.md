# The odd spectrum tells you which even question to ask

**Knowability Engine · E1 · 26 December 2026 UTC**

Research-Gate: diagnostic sealed arithmetic challenge followed by a mathematical classification. No optimization or promotion claim.

An observer measures the normalized counts of lattice points on odd shells. Suppose the lattice comes from a positive definite integral binary quadratic form representing 1. Exactly how many different geometries can agree with every reading?

**At most two, up to an integral change of basis.** Every tied pair can be distinguished with one adaptively chosen even coefficient. There is no finite list of fixed coefficient indices that always works. An exact measurement of the entire normalized series at $s=2$ also works, but its worst-case separation tends to zero.

![Where to ask, and how the signal changes with the instrument](boundary.png)

## A concrete prediction

Let $D_k=x^2+ky^2$ and $Q_c=x^2+xy+cy^2$. For a form $F$, write $r_F(n)$ for the number of integer solutions $F(x,y)=n$, counting both signs. The sensor gives $a_F(n)=r_F(n)/r_F(1)$, and $Z_F(s)=\sum_{n\ge1}a_F(n)n^{-s}$ initially for $\Re s>1$. A “shell” is the set of points at a fixed value $n$.

The square $D_1$ and rectangle $D_4$ agree on every normalized odd shell. An odd sum of squares has exactly one even coordinate. Swapping coordinates shows that exactly half the points have even second coordinate. Dividing that coordinate by two gives the rectangle. The normalization counts are 4 and 2, so the factor of two disappears. At shell 2 their replies are 1 and 0.

For a less familiar example, $Q_{4096}$ and $D_{16383}$ give identical odd data. Their first odd excess beyond ordinary squares is at 16383. The rule below reads one further odd value, then asks for 4096. It predicts **3 or 1**. The rectangle contributes just the two points $(\pm64,0)$. The other lattice also has four points with $y=\pm1$. Both normalize by two. This test used 8193 odd samples to locate the question. One additional reading means one after the odd information has been acquired.

## The sealed test

[Plan](PLAN.md) `ce4ebc221` · [Predictions](forecast.json) `e23d27d42` · [Outcome](panel.json) · [Independent phase check](phase.json)

The protocol deliberately used a small, supplied grammar, $b=0,1$ and $1\le c\le32$ in $x^2+bxy+cy^2$. The investigator knew the initiating pair and proposed the other families. Only the constructor was isolated from the labels. The six pairs are fixed tests of deductions, with two possible replies each. They are not twelve independent discovery trials.

| Identical odd observations | Compass question | Possible answers | Always ask 2 | Earliest disagreement |
|---|---:|---:|---|---:|
| $D_1,\ D_4$ | 2 | 1, 0 | separates | 2 |
| $Q_1,\ D_3$ | 4 | 1, 3 | tied | 4 |
| $Q_2,\ D_7$ | 2 | 2, 0 | separates | 2 |
| $Q_4,\ D_{15}$ | 4 | 3, 1 | tied | 4 |
| $Q_6,\ D_{23}$ | 6 | 2, 0 | tied | 6 |
| $Q_8,\ D_{31}$ | 8 | 2, 0 | tied | 8 |

[CatOS](../../neon_compass_aids/catos/v4/python/arithmetic_lfunc_v42.py) computed the diagonal forms. Its output is a logarithmic derivative. Recovering an odd $a(n)$ by Dirichlet division only needs odd divisors, so the adapter discards even terms before inversion. The mixed forms use independent quadratic root counts. The parent can build the entire source. The isolated Python constructor receives only 32 odd coefficients per request, without gamma factors, determinant, names, or the number of units. This is an audited data interface, not a hostile-code sandbox.

[Construction](construct.py) enumerates the 64 forms directly through 256 and retains every match. [Compass Q16](../../../../../EIGEN_HOLO/holo/container/compass_primon_v5.py) scores each of 32 candidate questions over **all** predicted replies with a uniform prior and one action per surviving form. We choose the smallest index maximizing expected score. Every separating question in a two-world tie has the same score. Plain first disagreement therefore matches all six selections. Stop any claim of a special scheduling advantage here.

Changing order and swapping sources preserved the forecasts. Withholding the answer retained both candidates. Removing the second candidate in each pair manufactured six singletons. That models six wrong decisions if the excluded source was true. An independent quadratic-equation counter checked every predicted coefficient through 256, including 96 subsequent odd and 127 other even readings per source. CatOS also reproduced all seven diagonal series through 256. The odd premise fails for $Q_3,D_{11}$ already at 3.

## Beyond the catalog

The following inverse is a deduction by the investigator after the sealed panel. It has no height cap. The engine did not autonomously invent this classification.

Choose a vector of norm one. It must be primitive, hence extends to a unimodular basis. In this basis the leading coefficient is 1. A shear $x\mapsto x+j y$ reduces the mixed coefficient to 0 or 1. Positivity forces the remaining coefficient to be a positive integer. Distinct reduced entries have different discriminants, so the list $D_k,Q_c$ has no duplicate classes.

For odd $n$ subtract the square contribution, $e(n)=a_F(n)-\mathbf1_{n\text{ square}}$. Stop at the first positive excess $m$, then read $m+2$.

| $(e(m),e(m+2))$ | Always possible | Additional possibility |
|---|---|---|
| $(1,0)$ | $D_m$ | $Q_1$ if $m=3$, or $Q_{(m+1)/4}$ if $m\equiv7\bmod 8$ |
| $(2,0)$ | $D_{m-1}$ | $D_1$ if $m=5$ |
| $(2,2)$ | $Q_m$ | none |

### Why the table is exhaustive

Except for $D_1,Q_1$ the normalization is 2. Only $y=0$ contributes below the minimum of the other rows.

* For $D_k$, $k\ge2$, the first odd contribution from $|y|=1$ is $m=k$ for odd $k$ and $m=k+1$ for even $k$. These give excess 1 and 2 respectively. Two steps later one would need $x^2=2$ or 3. The rows $|y|\ge2$ start at $4k>m+2$.
* For odd $c\ge3$, $Q_c=(x+y/2)^2+(c-1/4)y^2$. The first two odd contributions have $|y|=1$ and $x(x+y)=0,2$. Each adds four points. The other rows begin at or above $4c-1>c+2$.
* For even $c\ge2$, the parity of $Q_c$ is that of $x(x+y)$. Odd values force $y$ even. The map $(u,v)\mapsto(u-v,2v)$ sends $D_{4c-1}$ bijectively onto that sublattice, preserving the value. Both have two units. This gives precisely the extra class at $m=4c-1$.
* For $Q_1$ the three nonzero parity classes form one orbit under $(x,y)\mapsto(-y,x+y)$. Odd values occupy those classes equally. The even-$y$ slice gives $D_3$, whose two units account for a third of the six units of $Q_1$. The square exception was proved above.

Thus the table recovers the **entire** possible class even if the unknown form is arbitrarily tall. A short prefix with no positive excess does not justify a singleton. $D_2$ and $Q_3$ both have excess 2 at 3, but differ at 5. The second excess has a real purpose.

For even $c$, all values below $c$ come from $y=0$. At $c$ the four additional points of $Q_c$ contribute a normalized difference of 2. Any fixed finite menu of even shells fails by taking $c$ larger than its maximum. The two unit exceptions split at 2 and 4 as in the table. Under equal prior weights, exactly one bit of identity uncertainty survives on a paired fiber. This statement concerns an observation map and a prior, with no physical entropy identification required.

[Executable inverse](inverse.py) · [Falsification check](check_inverse.py) · [Results](inverse.json). After deriving the rule we tested both types at heights 1 through 256 and 511, 1024, 4096 and 10007, in other unimodular bases. All 520 inputs retained the source. There were 485 distinct predicted families, 133 paired families and 168 paired inputs. Some partners are outside the tested heights. These counts measure code checks. The proof carries the unbounded quantifier.

## What a missing prime actually hides

Set $u=2^{-s}$. Three exceptional factorizations are

$$
Z_{D_4}=(1-u+2u^2)Z_{D_1},\quad
Z_{D_3}=(1+2u^2)Z_{Q_1},\quad
Z_{D_7}=(1-2u+2u^2)Z_{Q_2}.
$$

For the square, both coordinates even give a scaled copy of the lattice. The even-norm points form another copy scaled in norm by 2 via $(x,y)\mapsto(x-y,x+y)$. Combining the odd half in the rectangular sublattice with the both-even part gives the first formula. For the hexagonal lattice all even norms come from both-even points. Combining them with one third of the odd points gives the second.

For general even $c$, set $R=D_{4c-1}$ and $H=2x^2+xy+(c/2)y^2$. Write $B_H$ for **half** its unnormalized series. It may have no norm-one vector. The full relation is

$$
Z_R=(1+2u^2)Z_{Q_c}-2u B_H .
$$

Sum over the three index-two sublattices. Every point is counted once except the both-even points, counted three times. The even-$y$ slice is $R$, the even-$x$ slice is $2H$, and $(x,y)\mapsto(-x-y,y)$ exchanges the last slice with the even-$(x+y)$ slice. This proves the identity by absolute convergence for $\Re s>1$, then by meromorphic continuation. At $c=2$, exchanging the axes gives $H=Q_2$ up to equivalence.

**Why no replacement Euler factor can fix the later cases.** For even $c\ge4$, neither member represents 2. Take $n=c$ if $c\equiv2\bmod4$, otherwise $n=c+2$. Then $n=2m$ for odd $m$. The first form represents $n$ at $(0,1)$ or $(1,1)$. The rectangle cannot, since $n<4c-1$ and $n\equiv2\bmod4$. A putative factor $\sum_{j\ge0}b_j2^{-js}$ must have $b_0=1,b_1=0$ from the coefficients at 1 and 2. Only those two terms can affect $2m$. This is impossible in either direction. Also $a_{Q_c}(2m)>0=a_{Q_c}(2)a_{Q_c}(m)$, ruling out ordinary multiplicativity of this partial series. A mixed shell can expose a second arithmetic component that a single-prime model cannot express.

On $s=1/2+it$ the same equation reads

$$
2^s Z_R(s)=2\sqrt2\cos(t\log2)\,Z_{Q_c}(s)-2B_H(s).
$$

A scalar model $1-\tau u+2u^2$ predicts a zero at $t=\arccos(\tau/(2\sqrt2))/\log2$. The first three pairs have $\tau=1,0,2$. For the last three, fitting the constant and linear terms forces $\tau=0$. Its first wrong coefficient is 4. At its predicted zero the observed magnitudes were **1.413, 1.081 and 0.694**. The missing term remains substantial.

[Independent theta integrals](phase.py) checked the companion identity at 24 points, including all six proposed zeros. The maximum absolute discrepancy was $2.44\times10^{-15}$. A determinant-one planar lattice has a rotated dual. Splitting its Mellin integral at 1 gives the pole term $1/[s(s-1)]$ plus the integral of its nonconstant theta terms against $v^{s-1}+v^{-s}$ for $v\ge1$. We undo the determinant and unit normalizations. Repeating with boxes of radius 16 and 22 checks stability. This is floating-point corroboration. The proof comes from counting. See the Lab's [phase calculation](../../../riemann_holtz_2612/PHASE_BALANCE.md) and [Epstein zeta background](https://mathworld.wolfram.com/EpsteinZetaFunction.html).

## A sharp instrument boundary on the complex plane

One exact real gas value, $s=2$, distinguishes each paired family once the odd data have localized it. For the two unit exceptions substitute $u=1/4$ into their factors. For every even $c\ge2$ the rectangle is literally the even-$y$ sublattice with the same normalization. Thus

$$
\Delta_c(s)=Z_{Q_c}(s)-Z_R(s)
=\frac12\sum_{y\ \mathrm{odd}}\sum_{x\in\mathbb Z}
 [(x+y/2)^2+(c-1/4)y^2]^{-s}.
$$

All Dirichlet coefficients of this difference are nonnegative. For any $\beta>1$,

$$
\sup_{\Re s\ge\beta}|\Delta_c(s)|=\Delta_c(\beta)>0 .
$$

The triangle inequality and monotonicity give the upper bound, attained on the real axis. This is an exact minimax result for **absolute complex error disks of radius $\epsilon$ per point**, independently selectable by an adversary. If $2\epsilon\ge\Delta_c(\beta)$, the midpoint reply is legal for both rivals at every point, even for adaptive sampling. Below this threshold one reading at $\beta$ suffices given the two predicted values. This argument does not cover stochastic noise, other normalizations, derivatives, or continuation into the critical strip.

At $\beta=2$ write $h=\sqrt{c-1/4}$ and $S_k=\sum_{j>0,\ j\ \mathrm{odd}}j^{-k}$. Then

$$
\left|\Delta_c(2)-\frac{\pi S_3}{2h^3}\right|\le\frac{S_5}{h^5},
\qquad \Delta_c(2)\sim\frac{7\pi\zeta(3)}{16c^{3/2}} .
$$

For each positive odd $j$ the two signs of $y$ cancel the half factor, leaving the half-integer sum of $f(x)=(x^2+h^2 j^2)^{-2}$. The integral on the whole line is $\pi/(2h^3j^3)$. On each unit interval the midpoint rule error is bounded by one eighth of the integral of $|f''|$ there, by integrating the Taylor remainder on both sides of the midpoint. With $A=hj$, $f'$ has one extremum on each half-line, so $\int|f''|=4\max|f'|\le8/A^5$ using $2|x|A\le x^2+A^2$. Sum the error over $j$.

[Exact rational bounds](precision.py) use a square-root enclosure, alternating-series bounds in Machin's formula and a monotone tail integral after 256. At $c=4096$ the [enclosure](precision.json) for the gap is $[6.30212113,6.30403822]\times10^{-6}$. The coefficient gap stays 2. The units of the two readings differ. Access to a high shell, an exact value of an infinite series and a normalized coefficient stream each carry their own costs.

The broader invariant is the sign pattern of the **difference** between explanations. A one-sided difference cannot gain absolute separation through phase interference in its half-plane of absolute convergence. Signed differences lose that guarantee. The [square half-turn](HALF_TURN.md) resolves the exceptional case. For example, $Z_{D_4}-Z_{D_1}$ has both signs. Establishing an optimal phase probe for signed differences is a separate question.

## Verification and attribution

* [FormalGen and Lean 4.37.1](kernel.json) verified [eleven statements](Delay.lean) with a frozen statement digest and a rejected boundary mutation. These cover the embedding and inverse, parity, lower bound, arbitrary delay, the missing point, and the mixed-shell witness. The finite cardinality deductions, full inverse table, Dirichlet algebra, midpoint bound and continuation argument are paper proofs. The lock was made after proof development.
* The [nine OpenCode Go workers](swarm.json) ran in three complementary batches with DeepSeek V4.1 Flash. The first model lookup failed. The same receipt and pinned route then verified. A worker given the square and its matching odd prefix through 31 derived the rectangle without its name or answer key. Other workers supplied the index-sublattice count, tested leakage and reciprocal symmetry, and audited the companion formula, impossibility and classification. We checked proposals directly. In the reduction review the shear must be $x\mapsto x+jy$. For an even diagonal parameter the second excess tests $x^2=3$. Both details are corrected above. There was no weight update, QEMU run or autonomous proof search.
* The AGS graph led to the phase-balance work. Its [direct theta method](../../../riemann_holtz_2612/PHASE_BALANCE.md) gives an independent complex check. The board's [Phase 28](../../../../../_refactor/handoffs/NEON-20261226020000.md) pointed to the Compass scorer. The [Catalytic Scientist](../../knowability_reports/scientist.md) separately found that a simple schedule matched a learned one. We report our schedule tie and leave the frozen lane alone.
* Related literature distinguishes [equality of represented sets](https://arxiv.org/abs/2404.09575) and [agreement on represented primes](https://jvoight.github.io/articles/quadforms-mcom-fixed-errata-071918.pdf) from the question tested here about normalized multiplicities on all odd integers. This is a limited prior-art check. No priority claim is made.
* The first full local replay used 22.96 seconds wall time, 8.52 user CPU seconds, 1.82 system CPU seconds and about 517 MiB peak reported RSS. It includes imports, repeat construction, independent counts, quadrature, arithmetic bounds and Lean. It excludes drafting, the external text workers, Git and plotting. This is a reproducibility observation, with no speed claim.

Run `bash replay.sh` from this directory on the Lab installation. It checks [input digests](inputs.sha256), uses the repository Linux Python environment for CatOS and SciPy, and the installed pinned Lean toolchain for FormalGen. `python3 -B chart.py` redraws the figure with system Matplotlib.

**Scope.** This finite-to-infinite result concerns normalized binary Epstein series under a norm-one promise. A discriminant would already identify the reduced form. Without the promise, other classes need separate treatment. Individual partial zeta series can fail multiplicativity. Their behavior cannot by itself establish an analogous ambiguity between primitive automorphic eigenforms.

## Follow-up on signed differences

The [half-turn prediction and proof](HALF_TURN.md) give the exact supremum for the exceptional square pair and distinguish it from the two one-sided cases. Independent Sol review checked the midpoint constant and nonattainment argument. The final replay including the direct half-turn sums took 21.04 seconds wall time, 8.87 seconds user CPU and 1.56 seconds system CPU, with 529116 KiB reported peak RSS. The later run used a warm environment. These timings are not a comparison.
