# Common replies and the cost of complex measurements

[E16 report](REPORT.md) · [Frozen protocol](PLAN.md) · [Public filters](filters.json) · [Constructive rivals](rivals.json) · [Exact audit](audit.json)

Research-Gate: diagnostic theorem and finite certificates, with a subsequent analytic generalization. No optimization claim.

## 1. Same observation problem in two domains

Index the public packet responses by $i=1,\dots,r$. At site $t$ the noiseless measurement is the complex number
$$Y(t)=\sum_i z_i P_i(t),\qquad z\in\mathbb R^r,\qquad \sum_i z_i=1.$$
There are three groups. The desired vector is $W=Bz$ where $B$ sums the coordinates in each group. A paid reading has **two** real components, with absolute complex error at most
$$ \epsilon\max(1,|Y(t)|),\qquad\epsilon=2^{-32}. $$
Errors may be chosen adversarially. Answers are estimates in $\mathbb R^3$ and error is maximum absolute error per coordinate. The menu is fixed and finite. One complex site costs one, including both components. The component count does not itself imply a lower bound on the number of sites needed to learn three totals.

### Infinite arithmetic waves

Each public group is an imaginary quadratic field of fundamental discriminant $-d$ with prime $d\equiv7\bmod 8$. The source is a positive normalized finite mixture of the ordinary $L(s,\chi)$ of nonreal ideal class characters at $s=5/4+it$. The field share is the sum of its mixture weights. Multiplicativity belongs to each pure source and need not hold for the mixture.

Write $C_g$ for the sum of inverse norm powers in one ideal class. Inversion pairs have identical series by conjugation. The [class count argument](../gas/LAW.md#2-why-a-constant-disappears-and-still-carries-the-answer) identifies this with the half Epstein series of a reduced form $[a,b,c]$ modulo simultaneous sign. The [classical theta series setting](https://mast.queensu.ca/~kani/papers/2013K.pdf) supplies the arithmetic background. On these fields the only self-inverse class is the identity, also checked by enumerating reduced forms. A class group of size $h$ therefore has odd order and all its nontrivial characters are nonreal. The model includes *every* such character.

Use one packet $P_g=C_1-C_g$ for each nonprincipal inverse pair. Character orthogonality gives
$$P_g=\frac1h\sum_\chi (1-\Re\chi(g))L(s,\chi).$$
The weights are nonnegative, sum to one, and vanish at the trivial character. Consequently the **entire positive packet simplex is physical**. Conversely
$$L(s,\chi)=\sum_g -2\Re\chi(g)\,P_g,$$
where $g$ runs over nonprincipal inverse pairs. The sum of the coefficients is 1 since the sum of a nontrivial character over the group is zero. Thus for a mixture
$$ \sum_{g\in d} z_g=W_d,\qquad |z_g|\le 2 W_d. $$
A legal wave may lie outside the positive packet simplex. This distinction is essential. The lower bound uses genuine positive packet mixtures. The upper bound allows signed packet coordinates, including pure characters.

A useful price follows from $\chi^2$ also being nontrivial. On the inverse pairs,
$$\sum_g(2\Re\chi(g))^2=\sum_g(2+2\Re(\chi(g)^2))=h-2.$$
By Cauchy–Schwarz each height has envelope $\max_d\sqrt{h_d-2}\,\|P_d(t)\|_2$ with the norm taken across that field's packet columns. The other bound is $\zeta(5/4)^2\le25$ by prime ideal splitting and the integral test. Take the smaller valid envelope, floor it from below at 1 and round upward. [audit.py](audit.py) checks this with integer squares.

For the challenge outside the packet simplex, [release.py](release.py) follows the split prime above 2 by index-two sublattices. The three parity sublattices of the form lattice give substitutions $(2x,y),(x,2y),(x,x+2y)$. The two on which the form is even correspond to multiplication by the two primes of norm 2. Divide the form by 2 and reduce. Starting at identity the resulting folded path, including both neighbors at each step, exhausts the class pairs of the first field in each panel. Thus the chosen split class generates the group and $-2\cos(2\pi j/h)$ gives the coordinates of a genuine character. The test checks a negative coordinate and normalization.

### Quantum walks

The combinatorial Laplacian of the cycle of length $d$ is $2I-S-S^{-1}$ with $S$ the cyclic shift. Its Fourier modes have eigenvalues $\lambda_j=2-2\cos(2\pi j/d)$. For the disjoint union of cycles of lengths $11,13,17$, allow any normalized state orthogonal to each component's constant mode. In
$$\langle\psi,e^{-itL}\psi\rangle=\sum_{d,j} z_{dj}e^{-it\lambda_j}$$
the coefficient is the total squared modulus on the pair $j,d-j$, $1\le j\le(d-1)/2$. They are nonnegative, sum to one and every such vector is possible by choosing square roots of weights in one mode per pair. Here $W_d$ is the probability on component $d$, and the envelope is 1. The spatial check exponentiates the actual cyclic matrices and projects the first column against cosines. The result is the model return amplitude in complex units. The experiment is mathematical, with no quantum hardware claim.

## 2. How the calibration encloses infinite series

[calibrate.py](calibrate.py) evaluates every packet by the [Fourier expansion of the half Epstein series](https://www.mdpi.com/2227-7390/11/4/917), including the nonconstant part. In the notation $y=\sqrt d/(2a)$, $s=5/4+it$ it is
$$
 a^{-s}\big[\zeta(2s)+y^{1-2s}\sqrt\pi\,\Gamma(s-1/2)\zeta(2s-1)/\Gamma(s)\big]
 +\frac{4\pi^s a^{-s} y^{1/2-s}}{\Gamma(s)}
 \sum_{k\ge1}\cos(\pi kb/a)\,K_{s-1/2}(2\pi ky)
 \sum_{j\mid k}(k/j^2)^{s-1/2}.
$$
The inner divisor factor is bounded by $3k^{3/4}$. For the omitted tail, the [cosh representation](https://dlmf.nist.gov/10.32#E9) gives $|K_{3/4+it}(u)|\le e^{-u}\sqrt{\pi/(2u)}e^{(3/4)^2/(2u)}<e^{-u}$ at $u>100$. With $q=e^{-2\pi y}$ the omitted sum starting at $k$ is at most $3k q^k/(1-q)^2$ before the outer multiplier. The evaluator checks the full tail is below $2^{-92}$ per form using $a^{-5/4}\le1$. It uses 920-bit ball arithmetic. Each recorded real coordinate is an integer divided by $S=2^{68}$, with error below $1/S$.

[independent.py](independent.py) enumerates forms by solving for $b$ from $a,c$, and counts both signs of vectors by direct boxes. The inequality $2f(x,y)\ge ax^2+cy^2$ guarantees coverage. This second calculation uses the split Mellin integral from [theta symmetry](../mirror/LAW.md), with $A=\sqrt d/(2\pi)$ and $x=n/A$. Each packet coefficient contributes
$$ a(n)\frac{x^{-s}\Gamma(s,x)+x^{s-1}\Gamma(1-s,x)}{A^s\Gamma(s)}. $$
The two terms from common poles cancel in a difference. Truncate after $N=\lceil(108+\pi t/2)A\rceil$. On the split integration range $v\ge1$ both powers in the integrals have magnitude at most $v$. Using $|a(n)|\le2n$, $q=e^{-1/A}$, the remaining absolute error is at most
$$\frac{4(A+A^2/(N+1))q^{N+1}}{(1-q)|A^s\Gamma(s)|}.$$
The 880-bit evaluation checks this bound is below $2^{-94}$ and that the second enclosure lies within the recorded $1/S$ coordinate margins. CatOS supplies the independent principal checks at $4n=(2x+y)^2+dy^2$ for $n\le64$. The entire panel is checked, including all omitted sites. Calibration is public and precedes any unknown signal.

## 3. Upper bound for any admissible reply

For a site set $I$ stack the real and imaginary parts of the packet columns into a real matrix $M$. A target row of $B$ is $h$. The estimator has an intercept $\beta$ and real coefficients $w$. Centering the columns and target exploits the exact normalization. [compass.py](compass.py) proposes $w$ by least squares and takes the mean residual as intercept. Both are rounded to dyadics of denominator $2^{48}$. These floats only propose an estimator. For the recorded matrix $\bar M$, let
$$ d_i=\beta + w^T\bar M_i-h_i,\qquad
 D=\begin{cases}2\max_g\sum_{i\in g}|d_i|&\text{gas},\\
 \max_i|d_i|&\text{walk}.\end{cases}$$
Here $g$ indexes fields. The mixture inequalities in §1 give $|\sum_i d_i z_i|\le D$. Put $Z=2\max_g|g|$ for the gas and $Z=1$ for the walk, so $\|z\|_1\le Z$. Calibration costs at most $Z\|w\|_1/S$. With caps $c_j$ from §1, each error disk contributes at most $\|(w_{j,R},w_{j,I})\|_2(\epsilon c_j+2^{-44})$. The last summand inside the parentheses covers rounding of a measured complex value to two 44-bit fractional words. Thus the total absolute error is bounded by
$$D+\frac{Z\|w\|_1}S+
 \sum_{j\in I}\|(w_{j,R},w_{j,I})\|_2(\epsilon c_j+2^{-44})+2^{-48}.$$
All terms are checked with integer arithmetic and outward rounding, including Euclidean norms via integer square roots. The three readouts may be negative or fail to sum to one within these tolerances. They are not projected or clipped. The claim concerns absolute share estimates.

## 4. Lower bound against adaptive observers

The observation response needs to be the same **before the policy is known**. The rival pair can depend on the sites selected along that response. This order of quantifiers is what makes the proof adaptive.

Let $r$ be the number of packet columns, $k=\lfloor r/2\rfloor$, $m=k+2$. At every menu site fix the packet centroid (uniform weight $1/r$ per column), calculated from the public table and rounded to 44 fractional bits. To propose a rival on a subset of $k-1$ sites, stack the normalization and both quadratures. Project the three field indicators onto the matrix nullspace and keep a direction with a large change in a field share. The search uses floating arithmetic. The proof checks the results independently.

For $H=2^{52}$, each stored vector $v$ has integer entries, $\sum v_i=0$, $|v_i|\le H$. The two physical mixtures
$$ z_i^\pm=\frac{H\pm v_i}{rH} $$
are nonnegative, normalized and their largest share difference is $2\max_g|\sum_{i\in g}v_i|/(rH)$. Every witness passes $1/4096$. [audit.py](audit.py) evaluates **both mixtures directly**, allowing $1/S$ calibration error per coordinate by positivity, and checks squared distances to the common replies are less than $\epsilon^2$. Thus the exact same rounded answers are legal even before transmission rounding. The original unknown radii are at least $\epsilon$. Every pair also separates at a site in the winning schedule by a gap exceeding two full uncertainty radii including rounding.

Run any deterministic strategy on this fixed reply table. If it stops after fewer than $k$ measurements, extend the set of distinct visited sites to size $k-1$. The stored pair for that set admits every reply along the path. Both worlds yield the same transcript and output. An estimate with strict error below $1/8192$ cannot be correct in both. Repeated queries can receive the same reply. An observer demanding a sure guarantee for every random seed is subject to the same argument. This leaves average cost and allowed failure probability open. A separate real-only witness uses all $m$ real rows and no imaginary ones.

The certificates prove an exact **measurement count for estimation**, on each specified menu. They do not imply the same minimum for merely distinguishing absence from a positive share. The rivals in general have positive mass on both sides.

## 5. How much of this is special to our sites?

The following is a **post-study theorem** using the same calibration. It applies to the three families above. Assume exact arithmetic and a menu of any fixed finite length $m\ge k$. Choose heights in a connected open interval of the real axis.

**Claim.** For Lebesgue almost every such menu, the minimum number of whole sites for exact noiseless estimation of the three shares is $k$. For each such menu, there is a positive accuracy threshold. Below it, the same minimum applies for sufficiently small bounded noise and sufficiently fine reporting precision depending on the requested accuracy. The exceptional set and the conditioning matter.

On the first $k$ sites of the frozen menu, stack the normalization row and both responses for each site. [rank.py](rank.py) certifies column rank $r$. On the first $k-1$ sites, stack the normalization and both responses, then append the first group indicator. This second matrix has full row rank $2k$. These are exact claims about the analytic functions at the sites. For each matrix (transposing the second), a dyadic left inverse $L$ proposed for the stored approximation $\bar A$ verifies
$$ \|L\bar A-I\|_\infty+\frac{n}{2^{68}}\|L\|_\infty<1,$$
where $n$ is the column count of the matrix to be left-inverted. The norms are maximum absolute row sums. The second term pays for every uncertain entry, including an unnecessary allowance on known integer entries. The largest combined bound is $31036\cdot10^{-15}$. If a true matrix killed a unit vector of infinity norm one, the displayed inequality would fail. The actual left inverses and bounds are in [rank.json](rank.json).

In each family all response coordinates are real analytic on the entire real height axis, by absolute convergence on an open complex strip or by finite exponentials. The rank certificates imply the existence of nonzero analytic minors as functions of the heights. A [nonzero real analytic function has a null zero set](https://arxiv.org/abs/1512.07276). There are finitely many relevant submenus. The rank conditions thus hold simultaneously on all size-$k$ and size-$(k-1)$ subsets of almost every menu, by reindexing and ignoring unused variables.

The first rank property gives a fixed exact linear inverse. At any shorter subset, the second property puts the first group indicator outside the observation and normalization row span. Its projection onto the kernel is nonzero. Small displacements in both directions from the uniform packet mixture change that share and remain positive. The common noiseless centroid then defeats every shorter adaptive tree. A fixed finite menu has only finitely many such pairs to consider, so the minimum of their positive share gaps is positive. Take the accuracy threshold to be half this minimum. The upper estimator has finite operator norm on the chosen sites, and the signal envelopes are uniformly bounded. One can therefore reduce the sensor error and output rounding sufficiently for any requested positive tolerance below the threshold.

No uniform tolerance across generic menus follows. For example, a cycle walk has eigenvalues in $[0,4]$. If all allowed times satisfy $0<t<\epsilon/4$, then $|e^{-it\lambda}-1|<\epsilon$. Every state admits the reply 1 throughout that interval, including on menus having the exact ranks. The one-ppm statement relies on the actual numerical margins in §§2–4. The argument says nothing about a policy allowed to seek exceptional heights from a continuum.

## 6. When should the instrument try to adapt?

Here is a general decision criterion. For a fixed set of sites and a reply history, retain all hypotheses compatible with that history. Under maximum coordinate loss with unrestricted vector estimates, the smallest worst-case error is half the greatest range of any target coordinate. Take each range midpoint for the upper bound and use each extreme pair for the lower bound, or take limits when extrema are unavailable.

A common reply that is hard on **every** smaller set attests that adaptivity cannot lower the budget. A family of hard pairs requiring contradictory replies at the first site would not attest this. This is why the experiment stores a single centroid in addition to the distinct pairs.

For a centrally symmetric convex set of inputs, linear measurements, fixed symmetric convex error sets and a linear target, a common worst reply exists automatically. If $x,x'$ fit one reply using errors $e,e'$, the two points $c\pm(x-x')/2$ around the symmetry center $c$ are legal by convexity and symmetry. They fit the center reply with errors $\pm(e-e')/2$ in matching order. They have exactly the old target separation. Each fixed set therefore has its largest range at the center reply. Follow any adaptive policy along that reply. A fixed policy querying precisely those sites achieves at least its worst-case accuracy with the same or smaller worst-case cost. This proof assumes that the estimate need not be an admissible state. Neither central symmetry nor a signal-independent absolute error holds in general for the gas. The explicit witnesses replace those hypotheses for the stated budgets.

**Counterexample for positive weights.** Consider a quantum state with probabilities $p_1,\dots,p_4$ on four orthogonal components. Allow exact expectation queries for just three projectors, returning $p_1+p_2$, $p_1$ or $p_3$. The decision is all four probabilities. Any fixed two projectors leave a pair of pure states indistinguishable, forcing error at least $1/2$. First ask for $p_1+p_2$ and then split the heavier pair with its individual query. Halving the lighter total gives maximum error at most $1/4$. Thus the symmetry argument cannot be applied just because a physical mixture has linear readouts. The decision to adapt depends on the geometry of the surviving alternatives and on the observable being estimated.

## 7. What the proof system checks

[Menu.lean](Menu.lean) formalizes equality of paths given matching replies, the adaptive common-history obstruction for query trees with arbitrary answer types, the restriction to subsets, normalization and positivity, the rounding implication, the two-estimate contradiction and a two-coordinate Cauchy bound. [FormalGen](kernel.json) checks the eight statements against a locked skeleton and a changed-hypothesis negative control. The Lean tree assumes correctness on every path with legal replies. The concrete witnesses show that the common path is possible up to the budget even if a policy only bounds its cost on legal histories. The class identities, analytic enclosures, integer audits, rank argument and subsequent general criterion are separate from this Lean proof.
