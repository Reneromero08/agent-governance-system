# The difference between naming a pure wave and testing purity

**Knowability Engine E8 · Mathematical results**

Research-Gate: diagnostic theory with explicit counterexamples. No priority or optimization claim. See the [run](REPORT.md), [frozen access](PLAN.md) and [E7 intervention law](../echo/LAW.md).

## 1. Turn the physical readings into a convex question

Let $C$ be the ideal class group of an imaginary quadratic maximal order of discriminant $D<-4$, of odd class number $h$. Identify a character with its inverse. A branch $i$ means the corresponding Hecke class-character series $L_i$, including the trivial character. For real $\beta>1$, each $L_i(\beta)>0$ by the absolutely convergent Euler product. A split rational prime gives two conjugate local factors. An inert prime contributes a positive factor at the square and a ramified factor is positive as well. The rows come from positive binary quadratic forms, with opposite nonzero vectors counted once. See [Kani on binary theta series](https://mast.queensu.ca/~kani/papers/2013K.pdf#page=2) and the [spatial argument](../../automorphic_instruments/hidden_euler/LAW.md).

Measure $F=\sum_i w_i L_i(\beta)$ with $w_i\ge0$, not all zero. At each chosen odd unramified split prime $p$, measure the **complete** primitive index-$p$ restriction $G_p$ with inherited weights. For the ideal class $g$ of one prime above $p$, write $\lambda_i(g)=2\Re\chi_i(g)$. The [index-line calculation](../echo/LAW.md) gives

$$
p^\beta(1+p^{1-2\beta}-G_p/F)
  =\sum_i \pi_i \lambda_i(g),\qquad
\pi_i=\frac{w_iL_i(\beta)}{F}.
$$

The same probabilities apply in every coordinate. Any desired probabilities can be realized, at any prescribed $F>0$, by $w_i=F\pi_i/L_i(\beta)$. Thus a convex coincidence is a collision of actual infinite series at the measured temperature, including the parent reading. The original total weight is free. A known original total would add the [E7 normalization constraint](../echo/LAW.md). Nothing here asserts the functions agree at other temperatures.

**Criterion.** A fixed set of single-prime interventions distinguishes one occupied branch from any larger positive support if and only if all joint signatures are distinct vertices of their convex hull. One coincident pair already permits a mixture of those two. A signature inside the hull of the others permits a positive imitation. Conversely an exposed point forces all mass on its unique label. Every vertex of a finite polytope admits a strictly exposing linear functional. This criterion also handles finite commuting observables whenever their readings have this same positive-mixture form.

## 2. Classification of two-prime instruments

**Proposition.** For odd $h\ge5$, two such prime interventions at a fixed $\beta>1$ can work exactly when $C$ is cyclic. A specified pair works precisely when, after exchanging coordinates and allowing inversion, its classes are $g,2g$ with $g$ a generator in additive notation. One intervention never suffices because there are at least three folded modes. The cost here counts child measurements after the common parent. Repeating a prime or adding an inert scalar cannot help. This result concerns fixed sets, without adaptive queries.

If neither class generates, take a nontrivial character $\alpha$ trivial on the first and a nontrivial $\gamma$ trivial on the second. Such characters exist on the respective proper quotients. The modes $\alpha\gamma$ and $\alpha\gamma^{-1}$ have the same two readings and are distinct even after inversion, since the group has odd order. Thus one class must generate. Conversely, with a generator, a double supplies

$$
\lambda_i(2g)=\lambda_i(g)^2-2.
$$

The first coordinate separates inverse pairs and the second places them on a strictly convex parabola. The difference between the tangent at $u$ and the value at $v$ has magnitude $(u-v)^2$. This is exactly the variance principle in one fewer conductor layer. The existence of split prime representatives in each desired class up to inversion follows from the [prime representation theorem, Cox §9](https://www.math.utoronto.ca/~ila/Cox-Primes_of_the_form_x2%2Bny2.pdf#page=200).

### Why no other pair works

This argument develops a rank obstruction proposed by Sol. Put $m=(h-1)/2$. Up to sign the second class is $kg$, $0\le k\le m$. In decreasing first-coordinate order $j=0,\ldots,m$, the second-coordinate ranks are
$$r_j=\min(kj\bmod h,-kj\bmod h),$$
with residues in $[0,h-1]$. Smaller rank means larger cosine. If a point has both a higher and a lower rank strictly on **each** side, the two chords joining like sides of the rank comparison bracket it vertically at its abscissa. It is a convex combination of other points. Three equal ranks also give a collinear obstruction.

For $k=0,1$ everything is collinear. A nonzero nonunit $k$ gives at least three occurrences of each attained nonzero rank, since the odd common divisor is at least three. For a unit, $k=2$ and $k=m$ give the double and its folded inverse. Assume otherwise $3\le k<m$. Write $J$ for the nearest integer to $h/k$ and $d=|kJ-h|$, so $1\le d<k/2$.

* If $d\ge2$ then $k\ge5$. At $J$ the rank is $d$. Earlier ranks 0 and $k$ straddle it. Rank 1 must occur later since earlier positive ranks are at least $\min(k,k-d)\ge2$ and the list is a permutation. At $J+1$ the rank exceeds $d$. For $h=kJ+d$ it is $k-d$. For $h=kJ-d$, $J\ge3$ and both $k+d$ and $h-k-d$ exceed $d$. Here $J+1\le m$ follows from $k\ge5$ and $h\ge 2k+1$.
* If $d=1$ and $J=2$ the only possibility is $k=m$, already handled. If $J=3$ and $k>3$, swap axes to reduce to $k=3$, since $3k\equiv\pm1$.
* If $d=1$ and $J,k\ge4$, use $J-1$. Its rank is $k\pm1$. The earlier indices 0 and 2 have ranks 0 and at least $2k-1$. The later index $J$ has rank 1 and $J+2$ has rank at least $2k-2>k+1$. Indeed $h\ge4k-1$ and $J+2\le m$.
* For $k=3$ the remaining unit cases have $h\ge11$. Use $J-1$ again. At $h=11$ the ranks are $0,3,5,2,1,4$. For $h\ge13$ the chosen rank is 2 or 4. Earlier ranks 0 and 6 and later ranks 1 and $m-1$ at $J$ and $m$ give the obstruction.

This proves the converse. [The finite audit](ranks.py) also tests these indices over 31,623 folded pairs $(h,k)$ through 501. It does not assume that every size is attained by a field in the run.

## 3. A five-intervention obstruction

Consider $C=C_5\times C_5$. Label characters by $(x,y)\in\mathbb F_5^2$ modulo simultaneous sign. Each nonzero class reads a linear form modulo sign, with residues $0,\pm1,\pm2$ returned as

$$A=2,\qquad B=t=(\sqrt5-1)/2,\qquad C'=-1-t.$$

We use $C'$ for the third value to distinguish it from the group. These values follow from the fifth roots of unity. In particular $t^2+t=1$.

**Proposition.** Three classes suffice to name every pure mode, and exactly five are needed to test purity against arbitrary positive mixtures. These are fixed single-prime interventions with the common parent paid separately.

Two projective directions cannot distinguish independent sign flips. Three distinct directions do distinguish pure modes. In coordinates $x,y$, the third has two nonzero coefficients. For $xy\ne0$ the sum and difference of the two terms are inequivalent modulo sign. At $xy=0$ no relative sign remains.

### Lower bound for purity

A set of four capable of distinguishing pure modes must contain at least three projective directions. Repeated folded probes can be replaced by fresh ones without losing information. Choose two directions occurring only once as the coordinates $x,y$. Both remaining probes then have both coefficients nonzero. On the three folded modes $0,u,2u$ there must be probes of **both** nonzero residue types at $u$. Otherwise the three images are collinear, after exchanging $u$ with $2u$ if needed. In fact $B=2t+C't^2$.

The coordinates already have type 1 at $u=(1,0),(0,1),(1,1),(1,-1)$ wherever nonzero. Thus at each of these four points at least one remaining probe must have type 2. A probe whose two coefficients have type 2 covers the axes and neither diagonal. A probe with two type-1 coefficients covers one diagonal and neither axis. A mixed probe covers one of each. Only two mixed probes covering opposite axes and opposite diagonals can work. Up to signs and order these are $q=2x+y$ and $2q$, or their reflections. [Lean checks the eight-by-eight enumeration](Expose.lean).

In the slice $q=1$, both extra readings are fixed. The mode with first two readings $(B,B)$ has a genuine positive replica
$$
(B,B)=t(A,B)+t^4(C',C')+t^3(C',A).
$$
The three weights are positive and sum to one. The corresponding residues are $(1,4)$ for the target and $(0,1),(2,2),(3,0)$ for its rivals. Thus even these four probes fail. Every smaller set can be extended to four, so the lower bound follows. This also explains the inferred weights in the [−37363 case](REPORT.md).

### Five suffice

Use $x,y,q,2q,x+y$. The $q,2q$ pair exposes all three values of folded $q$. It remains to check each slice separately. At $q=0$ the first two readings are $(A,A),(B,C'),(C',B)$, a triangle. In the $q=1$ slice the four outer points are $(A,B),(C',C'),(C',A),(B,C')$. In the $q=2$ slice they are $(A,C'),(B,A),(C',C'),(C',B)$. The fifth point in each is $(B,B)$. At $q=1$ it is the unique maximum of the $x+y$ response. At $q=2$ it shares the minimum only with $(A,C')$, which has different first coordinates. Thus it also becomes a vertex. This settles the full group independently of prime costs. The selected bank and the exhaustive lower-cost checks establish the realized optimum in the available prime list.

The group for $D=-37363$ is certified by 13 reduced rows, one self-inverse, and the full phase table. All entries are multiples of five in twenty-fifths, so every class character has order dividing five. Their completeness precludes a cyclic group of order 25. At $-4027$ the analogous phases are thirds. In $C_3^2$, every nonconstant coordinate has only two values. Distinct tuples of coordinate extremes are already vertices. Three directions distinguish all folded labels here by the same sign argument.

## 4. Why the transfer works and where it must fail

On the binary $d$-cube let $A_r$ sum the translations by words of Hamming weight $r$. These commute. At a Walsh character with frequency word $u$, the response is $\sum_{|s|=r}(-1)^{s\cdot u}$, depending only on $k=|u|$. This is the classical [Hamming scheme spectrum](https://www.combinatorics.org/ojs/index.php/eljc/article/download/v24i3p20/pdf/#page=12). For real $f$, let $P_t$ be continuous-time heat for the graph Laplacian. The ratios
$$
\frac{\langle f,A_rP_tf\rangle}{\langle f,P_tf\rangle}
$$
are convex means of these responses under the heat-weighted squared amplitudes. Arbitrary positive effective weights can be realized since every heat multiplier is positive. The branches here are spectral **layers**, not individual vertices or characters in a layer.

Counting paths of length two gives $A_1^2=dI+2A_2$. On the tesseract $A_3=A_4A_1$ and $A_4$ is an involution. Thus $A_3^2=4I+2A_2$. The five distance-three responses are $4,-2,0,2,-4$ in increasing layer order. The chosen pair exposes every one. A single response cannot. In the product with separate factor actions at least two probes per factor are necessary, by holding the other layer fixed. The direct product of two finite vertex sets consists of vertices, so two sufficient pairs suffice. For the three-cube the selected responses $3-2k,(-1)^k$ form a parallelogram. They do not need a square identity.

## 5. Verification boundary

[The six formal checks](kernel.json) concern the finite coverage reduction, radial and three-mode coincidences, the tangent identity, the tesseract cancellation and persistence of an affine tie. The analytic conversion, general group and geometric arguments, sign choices, matrix acquisition, numeric intervals and comparisons are separate. Sol reviewers proposed the ranks argument, the five-probe construction and positive heat transfer. The recorded hypotheses preceded the gas observations. The universal arguments are a mathematical synthesis. A targeted literature check found related theta, moment and spectral work but did not establish historical priority.
