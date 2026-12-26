# A 10,067-site existence bound for the direct gas

**Knowability Engine · Mathematical corollary after E15 · 26 December 2026 UTC**

Research-Gate: diagnostic theorem derived after the E15 protocol. No new measurement trial, parameter search, or change to the frozen study.

[Parent result](../gas/REPORT.md) · [Parent derivation](../gas/LAW.md) · [Count and bounds](bound.py) · [Lean statements](Thin.lean) · [Kernel receipt](kernel.json)

**There exists a fixed selection of at most 10,067 of the 64,885,921 E15 complex heights which suffices for the same zero versus 1/4,096 decision.** With exact calibration and exact linear projection, the absolute error of every field share is below **114.63 ppm**. The complete grid gave 22.926 ppm. The smaller set trades accuracy for fewer paid observations. This is an existence result. The sites, weights and projected estimator have not been computed.

The question changes once the possible waves are known to belong to a finite-dimensional space. The observer can preserve distances between those waves instead of extracting every coefficient accurately on arbitrary signals. It also has to preserve a direction that carries no unknown arithmetic at all, the constant function, because it pays an absolute noise floor.

## The instrument

Use all the [E15 assumptions](../gas/LAW.md#1-the-unknown-and-the-decision). Fold the two signs of height into a nonnegative grid with weights $\mu_t$ summing to one. Conjugation preserves the squared norm of a real combination of class waves. Regard each point in $\mathbb C$ as a pair of real readings, priced together.

Let $S$ be the real span on the grid of the constant 1 and every permitted single character series. There are 4,473 inverse pairs of nonreal characters across the 78 fields. Indeed if a finite abelian group has $h$ members and $s$ elements fixed by inversion, its character group also has $h$ members and $s$ fixed points. This follows factor by factor on cyclic groups. The nonreal characters therefore give $(h-s)/2$ pairs. Each pair gives a single series by conjugation of ideals. Counting the classes with $0<b<a<c$ among the reduced forms gives precisely this pair count. The 190 nonidentity self-inverse classes explain the difference from the 4,663 columns of E15. [The count](bound.py) uses divisors of $(d+b^2)/4$, independently of the E15 solver. Hence $r=\dim_\mathbb R S\le4474$. No independence assertion is needed.

Take an orthonormal basis of $S$ in the grid norm $\|f\|_\mu^2=\sum_t\mu_t|f(t)|^2$. Let $E_t$ be its two-row real evaluation matrix at height $t$. Then $M_t=\mu_t E_t^T E_t$ are real positive semidefinite matrices summing to the identity. The matrix lemma below gives nonnegative weights $\nu_t$ on at most $\lceil9r/4\rceil\le10067$ heights such that
$$ \|f\|_\mu^2\ \le\ \|f\|_\nu^2\ \le\ 25\|f\|_\mu^2\qquad(f\in S). $$
These weights need not sum to one. Calibration uses only the public response family. It can be extremely expensive.

Measure $Y=F+e$ at those heights and project by weighted least squares onto the restrictions of $S$. Lift that fit to $\widehat F\in S$. This is unique by the lower norm bound. Orthogonal projection fixes the true signal, so the restricted fit error is the projection of the noise. Pythagoras gives
$$\begin{aligned}
 \|\widehat F-F\|_\mu^2
 &\le \|\widehat F-F\|_\nu^2 \le \|e\|_\nu^2\\
 &\le \epsilon^2(\|1\|_\nu^2+\|F\|_\nu^2)
 \le25\epsilon^2(1+\|F\|_\mu^2)
 \le25\epsilon^2(9/4)^2 .
\end{aligned}$$
The last inequality comes from the [E15 mean-square calculation](../gas/LAW.md#why-the-common-noise-budget-is-small). No bound on the maximum pointwise reconstruction error follows. The fit need not itself be a positive mixture. The model and tail bounds are applied to the true wave only.

Apply the E15 decoder to this fit. Its demodulation operator has norm at most $\sqrt{1+12287\cdot10^{-25}}$ **from that very same grid norm** to the joint channel norm. The noise term grows at most fivefold while the true wave's tail, finite-window bias and rounding allowances stay fixed. Thus a conservative upper bound on the per-share error is
$$ 5\cdot22925965\cdot10^{-12}+2^{-48}<114.63\cdot10^{-6}<1/8192. $$
The decoder may be composed with the lift in exact arithmetic. If intermediate quantization is omitted, its half-unit allowance is simply unnecessary. This does not automatically pay for numerical errors in building or applying an approximate lift.

## The block lemma and its constants

This uses the barrier method of [Batson, Spielman and Srivastava, Theorem 3.1](https://arxiv.org/pdf/0808.0163#page=5) and its [positive semidefinite extension by de Carli Silva, Harvey and Sato](https://arxiv.org/pdf/1107.0088#page=2). We include the constants and noncommuting update because the price here counts a complex site as a whole. There is no priority claim for the sparsification method.

Suppose $\sum_i M_i=I_r$, $M_i\succeq0$, $r>0$. Initialize $A=0$, $u=15r/2$, $\ell=-3r/2$. Maintain $\ell I\prec A\prec uI$ and the two potential bounds
$$ \Phi^u=\operatorname{tr}(uI-A)^{-1}\le2/15,\qquad
 \Phi_\ell=\operatorname{tr}(A-\ell I)^{-1}\le2/3. $$
At each step move to $u'=u+5$, $\ell'=\ell+1$. The old lower gaps are at least $3/2$, so both shifted gaps $X=u'I-A$ and $Y=A-\ell'I$ are positive definite. Set $\Delta_U=\Phi^u-\Phi^{u'}$ and $\Delta_L=\Phi_{\ell'}-\Phi_\ell$ at the old $A$. Both are positive. For a proposed block $M$ define
$$ U(M)=\frac{\operatorname{tr}(X^{-2}M)}{\Delta_U}+\operatorname{tr}(X^{-1}M),
 \qquad L(M)=\frac{\operatorname{tr}(Y^{-2}M)}{\Delta_L}-\operatorname{tr}(Y^{-1}M). $$

The upper scores sum to at most $1/5+2/15=1/3$, since each old upper gap $x$ contributes $5/(x(x+5))\ge5/(x+5)^2$ to $\Delta_U$. For the lower side take old gaps $b_j$ and new gaps $a_j=b_j-1$. Put
$$ P=\sum_j1/b_j,\quad D=\sum_j1/(a_j b_j)=\Delta_L,\quad T=\sum_j 1/(a_j^2 b_j). $$
Then $\sum_i L(M_i)=1-P+T/D-D\ge1/3$ because $D^2\le PT\le T$ by Cauchy–Schwarz. Hence some nonzero block admits a positive $\alpha$ with $U(M)\le1/\alpha\le L(M)$.

For clarity, write $M=VV^T$. In the upper update $\alpha\operatorname{tr}(V^TX^{-1}V)<1$, so $X-\alpha M\succ0$. The Woodbury identity bounds the increase of its inverse trace by
$$\frac{\operatorname{tr}(X^{-2}M)}{1/\alpha-\operatorname{tr}(X^{-1}M)}\le\Delta_U.$$
On the lower side $Y+\alpha M\succ0$ and the trace decrease is at least
$$\frac{\operatorname{tr}(Y^{-2}M)}{1/\alpha+\operatorname{tr}(Y^{-1}M)}\ge\Delta_L.$$
Both estimates use that the largest eigenvalue of the positive semidefinite matrix $V^T X^{-1}V$ or $V^T Y^{-1}V$ is bounded by its trace. There is no simultaneous diagonalization of the blocks. Thus $A\leftarrow A+\alpha M$ preserves both bounds with the new barriers.

After $k=\lceil9r/4\rceil$ steps the lower barrier is positive and
$$\frac{15r/2+5k}{k-3r/2}\le25.$$
Divide the accumulated matrix by $k-3r/2$, combine repeated selections and multiply each selected coefficient by its original grid weight. This proves the claim.

## What would break the argument?

* A single selected complex site contributes rank at most two. Preserving an entire real span of rank $r$ therefore takes at least $\lceil r/2\rceil$ sites. The actual rank has not been computed. Field sums alone might require fewer readings.
* Preserving only the wave directions can leave the noise floor uncontrolled. On two equally weighted coordinates the span of $(1,0)$ is preserved exactly by weights $(1/2,M)$ for arbitrary $M$. The selected norm of the constant diverges. This defeats the proposed noise estimate without the added constraint. It does not prove every possible estimator needs a constant coordinate.
* Concentrating the sites in $|t|\le10$ cannot work. The [disjoint mixtures](../gas/LAW.md#4-a-uniform-obstruction-to-all-short-right-side-queries) allow the same transcript everywhere there. The bound reduces observation count and leaves the maximum available height at 1,622,148.
* This assumes a calibrated finite public span. New fields, a continuum of unknown spectral parameters, finite arithmetic in the calibration, or model misspecification require a new error analysis. A direct calibration table of 4,473 waves by 64,885,921 heights would have over 290 billion complex entries. There is no claim of a cheap algorithm or of a 6,445-fold runtime gain.

**General form.** Any finite real signal space with a weighted mean-square bound, a compatible downstream error guarantee and a sensor with this relative error floor admits the same reduction. The proof uses the real dimension, the number of components read together, and the norm controlling the decision. It never uses the length of an infinite series as a dimension. This leaves a concrete engineering question for a fresh arithmetic population. Can the Compass compute a certificate from a small set of sites directly, without first calibrating a massive response table?

### Checks

Run `python3 -B bound.py` and `python3 -B certify.py --check` here. [FormalGen](kernel.json) verifies six scalar Lean statements including the ceiling, the potential inequality conditional on its trace identities, the projection implication and the decision margin. The matrix lemma, analytic bounds and dimension argument are written proofs. The calculation checks the frozen parent digest and counts. It generates no site list.
