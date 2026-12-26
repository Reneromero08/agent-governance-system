# What the first reading buys

Research-Gate: diagnostic mathematics. The statements below are analytic arguments. See [formal scope](REPORT.md) for the smaller kernel-checked part.

## Setting and result

Write $K$ for an imaginary quadratic field and $\chi$ for a nonreal character of its ideal class group. Use the full unramified class series
$$L_{K,\chi}(s)=\sum_{\mathfrak a\ne0}\chi([\mathfrak a])\,N(\mathfrak a)^{-s}$$
over integral ideals. Conjugating the ideals shows that inverse characters have the same series and coefficients are real. Keep one of each inverse pair. Fix **one** real $\sigma>1$ and give the observer the calibrated table
$$A_{ji}=L_i(\sigma+ijh),\qquad j=1,2,\ldots,$$
where the $i$ multiplying $jh$ denotes $\sqrt{-1}$. A reading is one complex value of $Ax$, with $x$ a probability vector. Reading real and imaginary parts together costs one. Support is unknown.

**Sampling law.** Outside a countable exceptional set of positive steps $h$, the following hold simultaneously for all finite catalogues in this family. For $s\ge1$ and at least $2s+1$ available modes, the minimum worst-case costs to recover **every** vector supported on at most $s$ atoms are

| Access | Complex readings | How many sites to offer |
| --- | ---: | ---: |
| Sites chosen in advance | $s$ | $s$ |
| One choice after seeing the first block | $\lfloor s/2\rfloor+1$ | $s$ |

The adaptive lower bound allows fully sequential choice even among arbitrary complex linear functionals. The upper bound on a finite catalogue uses exact arithmetic, order and equality tests with a known table. For the countably infinite catalogue this is a query-tree existence result. No finite search of the unknown support or uniform error modulus is implied. For $s=1,2$ the costs agree. Three active atoms are the first opportunity for a strict difference.

## 1 · Why the same grid can work for all these waves

**Trace directions.** Take any $r$ different modes. At good rational primes the coefficient of $p^{-s}$ is the trace of the representation induced from $\chi$ on the Hilbert class field of $K$. Indeed the Galois group over $K$ identifies with the ideal class group by reciprocity. Conjugation acts by inversion since $\mathfrak a\bar{\mathfrak a}$ is principal. Over the rationals the group is the resulting semidirect product by an involution. On the subgroup the representation is diagonal with characters $\chi,\chi^{-1}$ and the involution exchanges the axes. This gives trace $\chi(g)+\chi(g)^{-1}$ at split primes and zero at inert primes, exactly the series coefficients.

The distinct lines are exchanged, so the induced representation is irreducible. Its determinant cuts out $K$, being $+1$ on the subgroup and $-1$ outside. Two such representations in the compositum of the finitely many Hilbert class fields can coincide only for the same field and inverse pair. Irreducibility and inequivalence survive inflation. Orthogonality of irreducible characters of this finite Galois group gives $r$ conjugacy classes with linearly independent real trace columns. [Chebotarev, Theorem 28.9](https://math.mit.edu/classes/18.785/2019fa/LectureNotes28.pdf) supplies arbitrarily large primes in each one. No linear disjointness of fields is required. See also [class field theory notes](https://math.bu.edu/people/drhast/Notes/Math845-Class-field-theory-notes.pdf).

**Many local phases, one real parameter.** Fix a finite set $J$ of distinct positive indices. Take the convergent Euler logarithms. Replace $p^{-ih}$ by $e^{i\theta_p}$, so site $j$ uses the $j$th power of the **same** phase. At a good prime with local eigenvalues $\alpha_{ip},\beta_{ip}$ the contribution is
$$\sum_{m\ge1}\frac{\alpha_{ip}^m+\beta_{ip}^m}{m}p^{-m\sigma}e^{imj\theta_p}.$$
All eigenvalues have unit modulus, with the missing parameter treated as zero at ramified primes. The logarithm tails converge uniformly in all phases. For any finite list of primes, the real flow $-h(\log p)_p$ is dense modulo $2\pi$ by the continuous Kronecker theorem and unique factorization. Approximate finitely many phases then bound the remaining tail uniformly. Thus the closure of the actual positive-$h$ log tuples contains every twisted tuple.

**An open subset of the closure.** Vary $2|J|$ separate large primes in each of the $r$ trace classes, fixing the other phases. The derivative column for one such prime, scaled by $p^\sigma$, is
$$\left(\lambda_i(p)\,ij e^{ij\theta_p}\right)_{i,j}+O_J(p^{-\sigma}).$$
Here $\lambda_i(p)=\alpha_{ip}+\beta_{ip}$. The higher-power terms in each entry have absolute scaled derivative at most $2j p^{-\sigma}/(1-p^{-\sigma})$. The realified vectors $(ij e^{ij\theta})_{j\in J}$ span all $2|J|$ coordinates since a real functional annulling every such vector is a vanishing trigonometric polynomial in distinct positive harmonics. Choose that many phases forming a basis and repeat the choice for each trace direction. As the primes become large this scaled square Jacobian approaches the tensor product of two invertible real matrices. It is invertible for sufficiently large choices. The inverse function theorem gives interior for the free phase image and hence for the closure of the flow. Componentwise exponentiation has invertible real derivative there.

**Simultaneous genericity.** No nonzero real polynomial in the real and imaginary entries of this finite rectangle can vanish on that entire curve, since it would vanish on an open set. For any one such polynomial, the restriction is real analytic and its zeros on $h>0$ are isolated. Taking the countable union over all finite rectangles and nonzero polynomials with real algebraic coefficients proves algebraic independence of the entire realified table over the real algebraic numbers outside a countable exceptional set.

This asserts neither interior for a one-parameter curve nor independence at any specified rational step. The same argument allows a countable list of fixed $\sigma$ values **separately**. Including negative indices along with positive ones introduces conjugation identities. Site zero has a vanishing imaginary row. Counting an inverse character twice gives identical columns. The proof uses absolute convergence and says nothing about the critical line.

## 2 · The adaptive upper bound

Let $k=\lfloor s/2\rfloor$. On any $m$ columns, $k$ complex rows and a constant normalization row have rank $\min(m,2k+1)$. Indeed each needed determinant is a nonzero polynomial, as seen by filling variable rows with coordinate vectors. On any proposed support of size at most $s$ this gives at most one compatible candidate after the first $k$ readings. Its entries are rational functions of the first rows and the real reply vector $y$ by linear elimination.

Let $B$ be the real algebraic numbers extended by **all** first-block table entries. Then $\operatorname{trdeg}_B B(y)\le s-1$ since the true weights sum to one and the support contributes only the choice of indices. Call an extra row bad if there exists any pair of distinct compatible candidates with equal reply on it. Their difference $v$ lies in $B(y)$ coordinatewise. A nonzero $v_i$ permits eliminating **two** entries, the real and imaginary parts in that row at index $i$, from the two equations for equality.

For $b$ bad rows, take the finite union of the row entries appearing in one witness per row. Write $M$ for its size counting real and imaginary coordinates separately. Their transcendence degree over $B$ is $M$. Adjoining $y$ first and eliminating gives
$$M\ \le\ (s-1)+(M-2b),\qquad b\le\lfloor(s-1)/2\rfloor.$$
No independence between $y$ and those rows was assumed. Among the $s-k$ unused rows of an $s$-site menu there must be at least one separating **all** candidates on this branch. For a finite dictionary, enumerate supports, keep nonnegative consistent solutions, merge duplicates and compare the predicted replies before choosing that one row. The final reading selects the candidate. Countably many possible atoms can yield infinitely many candidates. The least good index defines an abstract rule in this case.

**The crucial distinction.** An adversary can choose weights in response to the known measurement table. Algebraically prescribed test weights alone would hide the phenomenon. If the weights happen to be algebraic over $B$, every unused row already separates the candidates by the same count. This is why E17 tests the specially constructed collision weights.

## 3 · Lower bounds without a probabilistic model

**Fixed schedule.** Any $s$ sites suffice by the rank statement on support unions of size at most $2s$. Conversely take $2s+1$ atoms, $s-1$ arbitrary complex measurements and normalization. The real kernel has dimension at least two. On a circle in that kernel, the sets of vectors having at least $s+1$ positive or at least $s+1$ negative entries are disjoint open sets exchanged by the antipodal map. They cannot cover the connected circle. At a missed vector normalize the positive and negative parts separately. Both masses are nonzero and equal before normalization. The resulting disjoint probability vectors have at most $s$ entries each and identical readings. They differ by at least $1/s$ in one coordinate.

**Adaptive schedule.** For $s=1$ zero readings fail. Otherwise suppose $k=\lfloor s/2\rfloor$ readings suffice, padding early stops with repetitions. Use just $N=2k+3$ atoms. Follow the replies of the uniform mixture for the first $k-1$ readings. The affine slice $P$ of the simplex defined by this transcript has at most $2k-1$ independent equations including normalization. Its dimension is at least four because the uniform point is strictly positive. The fictitious dense input is legitimate for selecting the path. Every prefix slice has a vertex whose support is at most the number of constraints, so every prefix admits sparse realizations.

A point in the relative interior of an edge with support $S$ lies in a face of dimension $|S|-\operatorname{rank}(M_S)=1$ where $M$ is the equation matrix. This follows by setting its zero coordinates to zero and varying all others locally within the equalities. Hence every edge point, including endpoints, has at most $2k$ active coordinates. The **entire graph** consists of allowed inputs with a common prefix.

For completeness the graph of any $d$-polytope has a complete graph on $d+1$ vertices as a minor. Induct from a point. Choose a facet and a linear functional minimized there. The outside vertices are connected by ascending edge paths to the connected maximizing face. Such paths exist because incident edge directions generate the feasible cone at a vertex, and a generic tie-break on that face gives paths to one maximizer. Every facet vertex has an incident edge leaving the facet by the same cone fact. Contract the outside vertices into one and apply induction to the facet. For $d\ge4$ the graph has a $K_5$ minor and cannot be planar.

The last chosen measurement is the same function on this whole graph. A continuous injection into $\mathbb R^2$ of a compact graph would be a planar embedding. Thus two distinct allowed inputs give the same final reply. This proves the lower bound without assuming any continuity of the routing decisions. It also covers arbitrary continuous last measurements after a linear prefix. For noisy approximate recovery this graph argument alone gives no numerical gap.

## 4 · What this changes in Primon

For a dense finite catalogue of $r$ modes, $\lfloor r/2\rfloor$ generic complex sites recover all normalized weights. Even one fixed nonconstant algebraic linear contrast requires that many for sure exact recovery on the generic grid. With fewer readings, the normalization, observed rows and that contrast have full **row** rank by the same polynomial argument, extending the two fixed independent rows to a basis. On the centroid transcript perturb in a kernel direction changing the contrast, with small opposite steps to stay positive. This covers an adaptive choice of any positive grid indices. With only real parts the same reasoning costs $r-1$.

For the [78 fields](../thin/REPORT.md) and 4,473 modes this gives **2,236** exact complex readings for all shares or even one specified field share, versus 4,472 real-only readings. This is a noiseless generic-grid statement. It does not replace the earlier noisy detection bounds. A contrast deliberately defined by an observed table row need not be algebraic and is an immediate exception to extending the lower bound indiscriminately.

No countably infinite bounded dictionary in finitely many complex coordinates gives uniform positive separation even of its pure atoms. Here $|L_i|\le\zeta(\sigma)^2$ uniformly, so infinitely many columns have arbitrarily close pairs on any fixed finite menu. With any fixed positive noise budget and finite menu these can share replies on **every** site. Exact information and stable information differ.

## 5 · Context and verification limits

Related work includes [Booker and Thorne on Euler products outside the strip](https://arxiv.org/abs/1306.6362), [Pańkowski on integral shifts of zeta](https://arxiv.org/abs/2010.08332), and [adaptive compressed sensing under other recovery criteria](https://arxiv.org/abs/1306.6239). Their problems and conclusions differ from this exact sparse real-mixture query model. No literature priority claim is made. The trace, adaptive count and polytope arguments each received a separate adversarial reasoning review. The full analytic chain still needs external mathematical review. Finite replay checks a different, stronger-in-precision but narrower statement at a specified step.

## 6 · A stronger obstruction when the catalogue is unbounded

There is a way to remove even the finite-menu restriction from the noise obstruction. Allow the observer to choose **any** heights adaptively. Suppose a disk of absolute radius $\epsilon>0$ is always legal, as in E17. At fixed $\sigma>1$, each possible reply is centered in the complex square with both coordinates between $\pm M$, $M=\zeta(\sigma)^2$. An adversary can always return the nearest point on a square mesh of step $\epsilon$, at distance at most $\epsilon/\sqrt2$. Use at most
$$B=(2\lceil M/\epsilon\rceil+1)^2$$
symbols, no matter which height is requested. Even an adaptive tree of depth $q$ has at most $B^q$ distinct transcripts against that adversary. Distinguishing $N$ pure atoms, or estimating their distinct field shares to error below $1/2$, therefore requires
$$q\ge \lceil\log N/\log B\rceil.$$
This bound is weak for small catalogues. Its force is qualitative. No finite worst-case budget suffices for an infinite catalogue of distinct fields, even for a single active mode. The same proof works when every $\sigma$ stays above a fixed $1+\delta$. A method that moves arbitrarily near one would need another uniform bound.

For a **finite** table with exact adaptive identification by a finite menu, a positive noise radius exists for any prescribed positive tolerance if the corresponding bad-reply sets at that tolerance are disjoint. To see it for the block strategy, suppose every radius $1/n$ fails. There would be a common first response within $1/n$ of an obstructing pair for each continuation, each pair separated by at least the tolerance in some share and also indistinguishable at that continuation within $2/n$. The finite union of closed support simplices is compact. Take a simultaneous subsequential limit of the finitely many pairs and the bounded first responses. One exact first reply then permits an obstructing pair for **every** continuation, contradicting the separating row from §2. Returning any compatible point gives the tolerance. The argument gives no practical radius. E17 computes one by enclosing these sets explicitly.
