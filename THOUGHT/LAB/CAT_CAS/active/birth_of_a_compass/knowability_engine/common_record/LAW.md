# E21 · Which distinctions must a common record preserve?

Research-Gate: diagnostic theory and frozen arithmetic test. No tuning, promotion or changes to stopped lanes.

[Report](REPORT.md) · [Uniform error bounds](stream.py) · [Independent audit](audit21.py) · [Digital counterexamples](witness21.py)

## A criterion that survives a change of coordinates

Let $V$ have the calibrated real and imaginary components of each mode as columns. A packet is $Vx$ for $x\ge0$, $\mathbf 1^\top x=1$. The six rows of $G$ mark group membership. Write $m=Gx$ for the field masses. Allow a record $R(x)$ to be a **set** of possible outputs because the instrument has error.

A later question $q$ has a domain $D_q$ of valid packets. A common record supports a family of exact questions if and only if

$$x,y\in D_q,\quad R(x)\cap R(y)\ne\varnothing\quad\Longrightarrow\quad q(x)=q(y)$$

for every question in the family. Necessity follows by giving the same record to both readers. For sufficiency, return the common answer on every nonempty compatible set in the question's domain. This criterion applies to nonlinear readers and permits different promises for different questions. For binary answers a violation means one bit of worst-case residual Hartley entropy. A valid separation means zero bits. No prior distribution enters.

For all bounded linear mass questions, the corresponding geometry is particularly simple. For $d=m-m'$,

$$\sup_{\|c\|_\infty\le 1}|c^\top d|=\|d\|_1.$$

The maximizing coefficients are the signs of $d$. Thus control of one mass-vector error controls a continuum of questions, including unseen ones. Conversely, if a single record can come from masses more than $2\epsilon$ apart in this norm, some contrast must exceed error $\epsilon$ on at least one of them. A small observed error on a sample of contrasts alone would not prove this.

## Exact minimum dimension under affine recording

Assume an affine map $u\mapsto Au+b$ of the continuous complex response written in real coordinates, followed by optional deterministic processing or final rounding. Zero input error is legal. No side information about the packet is available. For a split $S\mid S^c$, a side answer is promised only when the support lies entirely in one side. Zero weights are allowed. Choose one actual representative column per field. Write $P$ for their six recorded columns before final processing and $K=\{z:Pz=0,\ \mathbf1^\top z=0\}$.

For nonzero $z\in K$, the positive and negative parts have equal nonzero mass. Divide each by that mass. The two mixtures now have disjoint field supports and identical recorded values. **All 31 splits require at least five dimensions.** In dimension at most four, $K$ contains a nonzero vector. A split separating its two supports exists, with zero entries assigned arbitrarily.

**All ten balanced splits require at least four dimensions.** In dimension at most three, $\dim K\ge2$. The unit sphere of $K$ is connected. The vectors on it with at least four strictly positive entries and those with at least four strictly negative entries form disjoint open sets. They are exchanged by negation, so they cannot cover the sphere. A vector outside both has at most three entries of either sign. Assign its zero entries to fill both sides to three. This gives a failed balanced split.

These are dimension bounds even if the late reader is nonlinear. They apply to the recorder class above. An arbitrary nonlinear encoder, intermediate digitization used as a code, a finite catalogue of packets or a count of payload bits poses a different problem.

## Constructions attaining the two bounds

On each E20 panel the augmented full-menu matrix has full column rank, as [checked in E20](../entropy/LAW.md). This permits an affine map to $m$. We fitted one on the enclosed centers and verified its finite-precision errors on the whole simplex. In the ideal map, five coordinates give $m_0,\ldots,m_4$ and $m_5=1-\sum_{j<5}m_j$. Sum the masses in $S$ and compare to $1/2$.

For four coordinates take the five barycentric entries

$$p_j=m_j+m_5/5,\qquad 0\le j<5.$$

Keep the first four and infer the fifth by normalization. These images put five fields at the vertices of a four-dimensional simplex and field 5 at its centroid. Represent each split by its side containing field 5. Suppose it also contains $r$ other fields. The sum of $p_j$ over those $r$ fields is zero on the opposite side and at least $r/5$ on the chosen side. For $r>0$ compare with $r/10$. This answers **30 of 31**, including every balanced question. When $r=0$ the centroid itself and a uniform mixture of the vertices coincide.

This is also an extremal result. Four dimensions must lose at least one cut, and this construction loses exactly one. More generally, for $n\ge3$ distinguishable fields with accessible exact masses, $n-1$ affine coordinates are necessary and sufficient for all cuts. A simplex with one field placed at its centroid retains all but that singleton in $n-2$ dimensions. For $n=2k\ge4$, the same connected-sphere argument with the cutoff $k+1$ proves that $n-2$ is also the exact balanced minimum. The numerical stability of these constructions needs a separate check on each new instrument.

## When even the grouping can change

For exact numerical answers on noiseless data, stack the desired linear questions as rows of $H$ on the mode weights. If a response is $Vx$, restrict both $V$ and $H$ to the zero-sum direction space $U=\ker\mathbf1^\top$. An exact writer exists precisely if

$$\ker(V|_U)\subseteq\ker(H|_U).$$

Indeed, a direction in the left kernel can be scaled down and added to an interior mixture without changing its record. All requested answers must stay fixed. Conversely the inclusion makes the rule $Vz\mapsto Hz$ on $z\in U$ well-defined and linear. An offset fixes one reference mixture. A basis of the image then needs just $\mathrm{rank}(H|_U)$ coordinates. Any affine writer with fewer coordinates has a kernel on $U$ too large to preserve the answers, even with a nonlinear decoder.

For two partitions into $a$ and $b$ groups, draw a bipartite graph joining groups that share a mode. Let $c$ count connected components. The stacked group indicators have rank $a+b-c$. A row dependence assigns two opposite constants across every edge, giving exactly one free constant per component. As their row span contains normalization, the exact dimension is **$a+b-c-1$**. Two six-group dictionaries require five coordinates if identical and ten if their overlap graph is connected. Every new independent mass question costs one coordinate. This prediction concerns exact linear totals, whereas binary promises and bounded precision require their own checks.

## Arithmetic and rounding

Use the [E20 disk and column enclosures](../entropy/LAW.md). Each real or imaginary center is an integer over $S=2^{68}$ within one integer unit. The allowed complex error at site $t$ is $2^{-32}\max(1,|F_t|)$. With centers $(X_{ti},Y_{ti})$, a common per-component outer radius in integer units is

$$e_t=1+\left\lceil\frac{\max(S,\max_i (|X_{ti}|+|Y_{ti}|+2))}{2^{32}}\right\rceil.$$

Convexity gives this bound on a mixture. Let $w_j$ be a row of signed integer weights, with denominator $Q=2^{56}$, and $v_i$ the integer column with first coordinate $S$. Let $h_{ji}$ be the desired vertex or centroid value. With $T=2^{24}$, the following includes coefficient fit, measurement uncertainty, and final rounding.

$$b_j=\max_i\left|\frac{w_jv_i}{QS}-h_{ji}\right|+
 \frac{\sum_t (|w_{j,t,x}|+|w_{j,t,y}|)e_t}{QS}+\frac{1}{2T}.$$

Every coordinate stays within $b_j$ because the fit error is affine on the simplex. Inferring the final entry gives total absolute error at most $2\sum b_j$. The [rational replay](verified21.json) bounds this by $5.331\times10^{-6}$ for five registers on either panel, below $1/8192$. It is below $1/10$ for four registers. Both cut thresholds therefore survive all legal errors.

**The fourth coordinate limit survives the actual fit.** Set $b=\max b_j$ for four registers. Before final rounding, take the five exterior representatives as barycentric columns of $C$, and one representative of field 5 as $q$. Inferring the last entry gives $\|C-I\|_\infty\le20b$ in maximum row-sum norm and $\|q-\mathbf1/5\|_\infty\le4b$. By the geometric series for the inverse,

$$\|C^{-1}q-\mathbf 1/5\|_\infty\le \frac{8b}{1-20b}.$$

The checked $60b<1$ implies positive weights. They sum to one because the columns and $q$ do. The smallest guaranteed weight exceeds 0.1999916 on both panels. The exact continuous outputs coincide and remain equal under final rounding. Separately, [witnesses.json](witnesses.json) verifies equal **digital** outputs even with equal outer weights and rounded center inputs.

## The 80 local measurements

[Late search](late.py) supplies either a separating linear score or two convex mixtures. [Audit](audit21.py) recomputes strict margins with integers, the outer radii above and projected rounding. For a rival it checks nonnegative integer weights summing to $2^{51}$ per side. Projected differences including center uncertainty are below $2^{-32}$. Since the largest absolute component of each normalized axis equals one, a movement to the common scalar midpoint along that component is inside the legal disk.

For the two lost principal cuts the ambiguity holds even without measurement noise. Form $M$ from two side mass rows and 80 projected equality rows with opposite signs on the two sides. For its center matrix $M_0$, take a dyadic approximate right inverse $B$ and candidate weights $x_0$. With $n=147$, $h=(1,1,0,\ldots,0)$ the audit checks

$$d=\|I-M_0B\|_\infty+(2n/S)\|B\|_\infty<1,\qquad
 \frac{\|B\|_\infty(\|M_0 x_0-h\|_\infty+4/S)}{1-d}<\min_i x_{0i}.$$

Hence $B(MB)^{-1}$ corrects the residual while keeping every weight strictly positive. Full row rank leaves $147-82=65$ free dimensions around this interior point. This is a failure of the frozen local directions. It leaves open whether another common set of local axes can succeed.

[FormalGen](kernel.json) checked nine [Lean implications](Record.lean) about equal records, signs, normalizations and thresholds, and rejected a changed statement. The connectedness, inverse bounds, numerical certificates and analytic input remain outside that formalization.
