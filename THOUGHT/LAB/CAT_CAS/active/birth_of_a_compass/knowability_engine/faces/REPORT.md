# E23 · The same observation can leave 139 bits or almost no uncertainty

Research-Gate: diagnostic theory and a frozen falsification. Mixed result. No tuning or promotion.

[Program ledger](../PROGRAM.md) · [Protocol](PLAN.md) · [Class obstruction](KERNEL.md) · [All calls](calls.json) · [Scores](grades.json) · [Entropy certificates](boundary.json) · [Replay](replay.sh)

**The Compass recovered the occupied face dimension in 11 of 22 standard packets.** All 11 others came from the same panel. One of its prime banks misses a specific direction across 34 modes. The blind reader correctly withheld an exact answer on every one. A calibrated reader using only the opposite bank recovered all 22 counts with 226 times fewer scalar readings. It had more prior information.

The most consequential result came from asking a different question about the same record. One mixture on panel B has eight necessary modes. Each of 139 other modes can independently be absent or present at sufficiently small weight. All those choices fit within the error on **every** recorded coefficient. Yet any bounded linear question agrees to within $3.65\times10^{-7}$ across all compatible mixtures. The question “is this weight exactly zero?” changes abruptly at a face of the simplex. A linear question changes continuously.

![Support, count and linear ambiguity on the same packet](cube.png)

## One observation, three geometries

The state $w$ is a point of the simplex $\Delta^{n-1}$ on inverse-paired, nontrivial ideal class characters. If its support is $I$, with $|I|=k$, the smallest face containing it has dimension $k-1$. The reader sees a noisy linear image $Y$ of that simplex. Let $\mathcal F(Y)$ contain every point of the fixed simplex whose predicted readings are within the stated intervals. It is a polytope under the unrestricted model. Requiring every present weight to exceed or equal $1/512$ cuts it into a union of separated pieces.

The [E22 linear questions](../future/LAW.md) lie in the cube $[-1,1]^n$. Their maximum answer gap on two possible states is $\|w-w'\|_1$. The question about support maps the same states into subsets of vertices. Its answer can change when the linear gap becomes arbitrarily small.

### A cube inside the uncertainty set

This stronger statement about **all subsets** is a post-grading corollary of the predeclared support-size test. Here is the proof for any finite set of bounded linear measurements. Take a legal point $w$ with strictly positive slack $\rho$ to every uncertain boundary. Ignore the exact normalization row, which every construction preserves. Assume all its present coordinates are necessary across $\mathcal F(Y)$. Put $m=n-k$. For every absent coordinate choose $0\le t_j\le b$ independently and set

$$w(t)=\left(1-\sum_{j\notin I}t_j\right)w + \sum_{j\notin I} t_j e_j.$$

Provided $mb<1$ and $2mb<\rho$, the point stays positive on $I$ and every measurement changes by at most $2mb$, since each coefficient lies in $[-1,1]$. The optional coordinates recover $t$ exactly. This is an affine copy of an $m$-cube inside the compatible set. Necessity gives the matching upper bound on possible supports. The cube need only occupy a tiny part of the polytope.

For the 22 standard packets [the exact checks](boundary.py) use $b=2^{-41}/\max(1,m)$. Positive original weights are mandatory because the calibrated left measurement pins each coordinate to an interval of radius $d_x$ and every original weight exceeds $2d_x$. Thus, **without imposing a minimum on alternatives**, the possible supports are precisely the supersets of $I$. This result is relative to the calibrated population and bounded-error model. It assumes no probability law for the errors.

| Question about panel B's equal eight-mode packet | Remaining possibilities | Measure |
|---|---:|---:|
| Which modes are active? | $2^{139}$ | 139 Hartley bits |
| How many are active? | 8 through 147 | $\log_2(140)=7.1293$ Hartley bits |
| What is any particular $c^\top w$ with $\|c\|_\infty\le1$? | Interval of width at most $2n d_x$ | $<3.65\times10^{-7}$ |
| Which are active if every present weight is at least $1/512$? | One support | 0 Hartley bits |

The last row relies on the additional promise. Without it, a pure packet and a two-mode packet can share identical bytes. The release includes four such pairs of records across both panels, two changing size 1 to 2 and two changing 8 to 9. Their extra mass is $2^{-41}$. There are **34 distinct byte records in 38 packets**.

This distinguishes Raúl's entropy-as-boundary hypothesis from any claim that one entropy number governs every question. The actual mixture also has collision entropy $H_2(w)=-\log_2\sum_i w_i^2$. Equal weights on eight modes give 3 bits. Putting 75% on one and dividing the rest equally gives $\log_2(7/4)=0.807355$ bits. Both occupy the same seven-dimensional face and have the same support uncertainty here.

## The frozen experiment

[Plan](PLAN.md) `ccc1d9672` → [release](release.py) and [reader](observer.py) `58abbcc5c` → [sealed predictions](calls.json) and [class calculation](KERNEL.md) `4b954996d` → [grading](grade.py). The class diagnosis followed a zero calibration gap and preceded grading. No prime was replaced. The reader receives packet bytes, integrity digests, dimensions, scale, error and a calibrated scalar separation bound. It does not load pure responses, identities, recipes or the class diagnosis. This is a reproducible process split within one repository. A person with the private file could read the key.

[The arithmetic source](source.py) reuses E22's two populations, with six fields each and 105 or 147 modes. The new banks contain the first 448 primes above 8192, from 8209 to 10193 and from 10211 to 12373. For each pair of distinct primes, the program constructs roots at the composite norm by combining the prime congruences, reduces the corresponding forms and sums their characters. It never multiplies two fitted prime responses to generate the genuine mixed channel. The generator does apply the known weights to produce simulated instrument readings. These channels share arithmetic machinery and exact latent weights.

Across 12 fields, the source checked 602,112 field/product cases including inert cases. On 151,769 split pairs it verified the resulting class multiset against multiplication. Additional controls counted 1,532 individual form shells by direct lattice enumeration and compared 768 low principal counts with CatOS. The characters give coefficients of the [infinite class $L$-functions](../menu/LAW.md). This experiment reads finite coefficients directly. It does not extract them from anonymous critical-line samples. A positive mixture need not have its own Euler product.

### The invariant and its failure

Let $U,V$ have a first row of ones followed by $a_p/2$ and $a_q/2$ respectively. The $225\times225$ matrix of the marginals and mixed readings $a_{pq}/4$ satisfies

$$M=\begin{pmatrix}1 & \nu^\top\\ \mu & Z\end{pmatrix}
 =U\operatorname{diag}(w)V^\top,\qquad
 \operatorname{rank}(M)=1+\operatorname{rank}(Z-\mu\nu^\top).$$

This factorization follows by multiplicativity on each pure mode. With both banks injective on the support, the rank of the residual is $k-1$ in any invertible coordinates on the two measured spaces. The noise margin still depends on the basis. When $U$ is injective, the exact rank loss equals the dimension of the part of $\ker V$ supported on $I$.

[Integer class incidence](structure.json) gives ranks 105 and 105 on A, 147 and 146 on B. Two folded classes, 9 and 34, are missing in the right bank for discriminant $-3119$. Their difference is invisible. Undo the invertible cosine change of basis and the missing direction touches all 34 modes of that field. The [proof](KERNEL.md) predicts rank loss precisely when all 34 are active. The 146-mode packet omitted one of them. The 147-mode packet included them all. Their raw matrices differ, their ranks coincide.

![Where rank misses an active dimension](faces.png)

| Frozen result | A, 105 modes | B, 147 modes |
|---|---:|---:|
| Standard packets with lower bound equal to true clean matrix rank | 11/11 | 11/11 |
| Lower bound equal to number of modes | 11/11 | 10/11 |
| Correct exact count certified by the blind reader with the weight promise | 11/11 | 0/11 |
| Ambiguous standard calls | 0 | 11 |
| Correct calibrated left counts with the promise | 11/11 | 11/11 |
| Broken controls called resolved by rank alone | 6/6 | 0/6 |
| Broken controls rejected by rank alone | 0/6 | 0/6 |
| Planned two-inverse consistency test, broken controls rejected | 6/6 | unavailable |
| Additional left-inverse consistency test, broken controls rejected | 6/6 | 6/6 |

The failure under calibration on B prevents a full pass. Its blind upper bound stayed 147 even when the realized support missed the kernel. This is a limitation of the frozen test. It does not imply every count in the returned interval is feasible under the weight promise.

### A confident rank can describe a broken instrument

Independent draws of the two factors have the right marginals but give a product matrix of rank one. A second control rolls the product rows by one without rolling the marginal. On A the blind reader declared counts 1, 1, 1 on the independent controls and 4, 9, 33 on the shifted controls for source sizes 3, 8, 32. None of the six records is consistent with the assumed common source. B remained ambiguous on all six controls. This is why the rank claims are conditional on source consistency.

With a calibrated left inverse the entire product matrix can be checked against the right responses one cell at a time, even on B. This additional diagnostic was introduced after the calibration failure. It rejects all 12 broken records and none of the 26 legal ones, twins included. Small residuals are necessary for consistency. Passing these inequalities alone does not prove existence.

### Error accounting

The grid is $2^{-36}$ with perturbations of five grid units and entry ceiling $\epsilon=2^{-32}$. The source encloses character values with 192-bit Arb and uses integer centers with error at most $4/2^{52}$. The constant is exact. The spectral error in a matrix is bounded by $\eta=225\epsilon=5.239\times10^{-8}$ rounded up.

* **Calibration.** Approximate inverses are proposed numerically and rounded on a $2^{-48}$ grid. Bound $\|LU-I\|_F$ by $d_L$ with the source error included. Then $s_U=(1-d_L)_+/\|L\|_F$ with an upper bound on the denominator is a safe lower bound on the smallest singular value. Similarly for $V$. Restricting to active columns preserves these lower bounds. When both are positive, all nonzero singular values are at least $s_U s_V/512$ under the promise. This is $0.00047626$ or more on A and zero on B.
* **Blind rank.** The reader rounds its proposed SVD on a $2^{-48}$ grid. Integer arithmetic bounds both Gram deviations by $g<1$ and the factorization residual by $f$ in Frobenius norm. Each observed singular value lies between $(1-g)D_i-f$ and $(1+g)D_i+f$. Lower endpoints above $\eta$ witness true directions. Count upper endpoints plus $\eta$ reaching the promised positive gap for the upper bound, capped by $n$. A zero gap gives only the cap.
* **Calibrated marginal.** With maximum absolute row sum $a$ of $L$, the coordinate error is at most $d_x=d_L+a\epsilon$. It is below $8.75\times10^{-10}$ on A and $1.239\times10^{-9}$ on B. Thresholding at half the promised floor separates zero from positive. Without a floor, any pair in the same fiber still differs in $\ell_1$ by at most $2n d_x$. For $\hat x$ the recovered marginal, the purity estimate $\|\hat x\|_2^2$ has error at most $2d_x+nd_x^2$.
* **Paired checks.** With a right inverse $R$, defect $d_R$, row bound $b$ and marginal error $d_y$, the recovered $J=LYR^\top$ differs entrywise from $\operatorname{diag}(w)$ by at most $d_J=d_L+d_R+d_Ld_R+ab\epsilon$. Test all off-diagonal entries, diagonal ranges and normalization. The covariance identity gives the purity estimate $1-\operatorname{tr}J+\hat x^\top\hat y$, with error at most $nd_J+d_x+d_y+nd_xd_y$. On A the bound was $2.436\times10^{-7}$ rounded up versus $1.748\times10^{-9}$ for one marginal. The direct estimate is tighter. The JSON stores rational purity bounds and descriptive base-two logarithms.
* **Extra one-sided check.** Each column of $LY$ must agree with $\hat x_i V_{ji}$ up to $2d_x+(1+d_x)4/2^{52}$ using the stored right centers. The largest legal residual was below $1.86\times10^{-10}$. The smallest corrupt residual exceeded $0.0555$.

## Cost, scope and next move

Each packet costs 448 marginals and 50,176 composites, or 50,624 nonconstant real values. The simpler calibrated count uses 224 of those same readings at the same precision. The blind rank method receives a calibration bound derived from both response tables. Direct inversion requires the left dictionary. The full consistency audit uses both tables. Neither access nor the cost of calibration is free. No advantage over the calibrated baseline for counting or entropy was found.

Three Sol reviews challenged the rank law, error margin and arithmetic independence. The [graph's Q15 warning](../../../../../_refactor/CONNECTIONS.md#two-controls-for-reusing-measurements--2026-12-14) motivates keeping covariance scale separate from probability. The [paired-control discussion](../../../../../_refactor/handoffs/GRAPH-20261226094254.md) and [two-sided checks](../../../../../_refactor/handoffs/NEON-20261226093000.md) informed the controls. FormalGen [verified six Lean statements](kernel.json) covering the two-mode formulas, modular nonvanishing test, doubled classes, equal-column shift and threshold logic. The rank argument, support cube and numerical certificates have mathematical or executable checks outside that formal subset.

**Next question.** Can a reader that never receives the mode dictionary predict which new arithmetic measurement will distinguish its surviving alternatives? A square of a split prime doubles its class phase. The [class argument](KERNEL.md) supplies a human baseline for detecting the missing direction. Require a withheld channel, a wrong-channel control and a fresh arithmetic transfer. Simply supplying the class labels or adding rows to this same table would leave the main question open.

Run `bash replay.sh` in this directory with the Lab environment, Python FLINT, Matplotlib and Lean 4.37.1. It regenerates the independent shells, compares byte digests, replays the reader through a pipe and verifies the graded results, corollary, Lean receipts and charts. Linear algebra proposals and figure bytes are environment-specific. Exact arithmetic checks bound the proposals.
