# A four-reading test for support at one discriminant

Research-Gate: diagnostic mathematical argument and counterexamples. No optimization or novelty claim.

[Experiment](REPORT.md) · [Plan](PLAN.md) · [Spin transfer](TRANSFER.md) · [Seven Lean statements](Mirror.lean)

## A field test with no upper bound on missing fields

Let $F(s)=\sum_i w_i L_i(s)$, a finite sum with fixed real $w_i>0$. Each normalized $L_i$ is an ideal class character series for an imaginary quadratic maximal order of absolute discriminant $d_i>4$. The characters may vary. Inverses give the same series. Let T be a proposed positive integer discriminant magnitude.

**Claim.** One can choose two integers $3\le m<n$ using T alone such that four exact real values of the analytic continuation of F decide whether every contributing field has magnitude T. No original total amplitude, largest possible $d_i$, list of modes or lower bound on $w_i$ is needed. For the three T in this experiment, *any* three of these particular four coordinates fail on the class of positive mixtures. We make no lower-bound claim for other interventions.

### Why the reflection knows the field

For $Q=ax^2+bxy+cy^2$ of discriminant $-d$, count one of each opposite pair of nonzero vectors. Normalizing the Gram matrix by $2/\sqrt d$ makes its determinant one. In two dimensions the inverse of this matrix is its conjugate by a quarter turn. Poisson summation gives $\theta_Q(t)=t^{-1}\theta_Q(1/t)$ for the full theta sum with exponent $-2\pi Qt/\sqrt d$. Taking a Mellin transform and splitting at one gives reflection of the completed partial series, with the constant term treated meromorphically. Combining by ideal class characters gives

$$\Lambda_i(s)=\left(\frac{\sqrt{d_i}}{2\pi}\right)^s\Gamma(s)L_i(s)=\Lambda_i(1-s).$$

For the theta-series correspondence see [Kani, *The Space of Binary Theta Series*](https://mast.queensu.ca/~kani/papers/2013K.pdf#page=2). These are classical inputs. Our witness below uses the discrete scale and positivity across an unknown mixture.

Write $s_j=1/2+j$. Measure $R_j=F(s_j)$ and correct the other side in **target units**,

$$Y_j=\left(\frac{4\pi^2}{T}\right)^j
 \frac{\Gamma(1-s_j)}{\Gamma(s_j)}F(1-s_j)
 =\sum_i w_i (d_i/T)^j L_i(s_j).$$

The detector can compute the correction without any $d_i$. Put $D_j=Y_j-R_j$. A single foreign field has a nonzero defect, but contributions from opposite sides of T cancel. In fact if their unit defects are $-u,v$ with $u,v>0$, weights $v,u$ cancel them exactly. Replacing ordinary readings with their leading term 1 would give an elementary moment problem. That shortcut is unsafe because the weights $w_i L_i(s_j)$ change with j.

### A separating linear measurement

Write $x=d/T$ for one component. The slope of its two defects, away from $x=1$, is

$$r(x,L)=K(x)\frac{L(s_n)}{L(s_m)},\qquad K(x)=\frac{x^n-1}{x^m-1}.$$

$K$ is strictly increasing for $x>0$ with removable value $n/m$ at one. Indeed it is the secant slope of $t^{n/m}$ between 1 and $x^m$, a strictly convex function. By the ideal Euler factors $|a(k)|\le\tau(k)\le k$. For $j\ge3$ the first omitted term and an integral give

$$|L(s_j)-1|\le\sum_{k\ge2} k^{1-j}
 \le B_j=2^{1-j}\left(1+\frac{2}{j-2}\right)<1.$$

Set $x_\pm=1\pm1/T$. The two possible slope ranges obey

$$d<T\ \Longrightarrow\ r\le A=K(x_-)\frac{1+B_n}{1-B_m},\qquad
d>T\ \Longrightarrow\ r\ge B=K(x_+)\frac{1-B_n}{1+B_m}.$$

If T = 1 take the continuous endpoint value $K(0)=1$. Choose $A<B$. Existence follows by trying $n=2m$ since $K(x)=1+x^m$ there. The upper-side bound tends to infinity and the lower-side bound tends to 1. The executable enumerates a bounded menu and explicitly fails if it finds no certificate.

With $a=(A+B)/2$ define

$$S=D_n-aD_m,\qquad \gamma=(1-x_-^m)(1-B_m)(B-A)/2.$$

On the low side both $x^m-1$ and $r-a$ are negative. On the high side both are positive. The integer gap gives $|x^m-1|\ge1-x_-^m$ by convexity. Each off-target contribution is at least $\gamma w_i$ and on-target contributions vanish. Therefore

$$S\ge\gamma\sum_{d_i\ne T}w_i,\qquad
 S=0\ \Longleftrightarrow\ \text{all occupied fields have magnitude T}.$$

The proof survives any other family with the stated corrected reflection law and uniform bounds. A common gamma factor and known sign matter. Unknown phases, negative weights, a continuum of scales, a measurement-dependent mixture or a mismatched archimedean factor can invalidate the test. This is a statement about a **shared scale**, not the number of distinct characters at that scale.

### What survives measurement error

Round the four corrected scalar values to b fractional bits with no overflow. Then each defect has error at most $2^{-b}$, and S has error at most $E=(1+a)2^{-b}$. A measured score above E proves foreign support under the model. Below $-E$ the assumptions are contradicted. Otherwise retain uncertainty. In every consistent case the original foreign mass is at most $(\widehat S+E)/\gamma$. Mass above $2E/\gamma$ is sufficient for guaranteed detection. There is no common finite precision that rejects every arbitrarily small contribution. For other error bars propagate their absolute errors through the four linear coefficients.

If either individual defect exceeds its own tolerance in absolute value, it already rules out the proposed field. This vector check is at least as sensitive to contradiction as the linear combination at the stated box errors. The contribution of the proof is that for exact readings **the two defects together cannot cancel**, and a quantitative bound follows even when the observer cannot reject.

## What any three of the four values lose

Every three-coordinate projection keeps a complete pair at some index j and one value at the other. Work in corrected units, placing the complete pair first. Target columns all have the form $(a,a,b)$. Suppose two target characters give independent columns. A positive combination of one lower and one higher donor can make its j defect zero, giving a vector $(x,x,y)$. This belongs to the plane spanned by those two target columns. Start with both target amplitudes positive. Add a small positive multiple of the foreign vector, subtracting its signed coordinates in the target basis from the target weights. They remain positive for a sufficiently small multiple. The resulting mixture has outside support and exactly the same three readings. This is an obstruction to **any** decision rule on that projection.

The numerical audit checks the required nonzero determinant by balls in every target. Each determinant works in every projection because both target columns have equal ordinary and corrected values at each index. The six worked examples are stronger for the two masks retaining both ordinary values. Each imitates one pure character using only foreigners, including the chosen E8 local coordinates. We have not shown the stronger statement for the other two masks. In the spin domain the edgeless graph and a connected graph with zero disagreement weights give $(1+z)^T$ and $1+z^T$. Their ratios at $z,z^2$ differ because $(1+z)^T/(1+z^T)$ is strictly increasing for $0<z<1$ and T ≥ 2. Both smaller and larger graphs are available.

## Why one more prime cannot be a universal local rule

The prime 2 control succeeds on the six chosen examples. More generally take the trivial class character, whose local factors are those of the quadratic field zeta function. For any fixed finite prime set, choose distinct prime magnitudes $d\equiv3\bmod4$ in one coprime residue class modulo eight times the product of the odd primes in the set. Infinitely many exist by Dirichlet's theorem. They have identical splitting at every chosen prime, including 2. More directly, for an already chosen prime T outside that set one can take the residue T. All local factors and all their powers agree. One overall normalization can be matched by rescaling. This obstruction covers fixed finite local observations with one free parent normalization. It does not cover independent global values, nor does it assert that every specified nontrivial character can be imitated at every proposed set of primes.

## Scope of the computation and proof

For a nontrivial mode the origin and pole terms cancel. The spatial source evaluates at $s=1/2-j$ using the full continuation formula with $\alpha=2\pi/\sqrt d$,

$$\Lambda(s)=\sum_{k\ge1} a(k)
\left[(\alpha k)^{-s}\Gamma(s,\alpha k)+(\alpha k)^{s-1}\Gamma(1-s,\alpha k)\right].$$

For $\alpha k>2j$ each of the two integrands on $t\ge1$ is bounded by $e^{-\alpha k t+j(t-1)}$. Integrating both, multiplying by $|a(k)|\le k$ and summing after H gives remainder at most $4e^{-\alpha(H+1)}/[\alpha(1-e^{-\alpha})]$. The independent right sum through N has tail at most $N^{2-j}/(j-2)$. The heat routine counts vectors in a box using both exact coordinate bounds. The right routine solves a quadratic for each shell. They share class assignments and the code compares counts on the overlap. This is independent summation, with a common mathematical source.

The sublattice check walks the folded cycle at p and verifies both directions of the q action two steps away at every site. The exact [primitive restriction identity](../echo/LAW.md) then gives $G_p/F=1+p^{1-2s}-p^{-s}2\cos(2\pi/h)$ and the corresponding double angle at q for every selected mode. Their agreement is exact even if some rounded children are indistinguishable from the parent.

[FormalGen](kernel.json) verifies the algebra of cancellation, three-column absorption, squared reflection, the conditional per-source lower bound, finite aggregation, error propagation and the mass implication. The theta correspondence, real inequalities for the slopes, interval implementation and graph enumerations are outside the Lean kernel. The mathematical proof and the computational checks have different scopes.

## Corollary after the experiment · Remove the supplied target

With exact real arithmetic and adaptive access even T need not be supplied. Start at $m=3$ and form

$$C=\frac{(4\pi^2)^3\Gamma(1-s_3)F(1-s_3)}{\Gamma(s_3)F(s_3)}
=\frac{\sum_i w_i L_i(s_3)d_i^3}{\sum_i w_i L_i(s_3)}.$$

If the support is one field, C must be an admissible integer cube. If it is not, the observer can reject a common discriminant now. Otherwise take its positive cube root T. Even a perfectly balanced mixture can return a genuine cube. Reuse the first two readings. Choose $n=6T$ and take just the second pair.

To see why this always works, $B_3=3/4$, $B_n\le3/64$ and $x_+^{6T}\ge64$ by Bernoulli's inequality. Also $(x_+^3-1)/(1-x_-^3)\le7$ by expansion for $T\ge1$. Thus

$$A\le\frac{67/16}{1-x_-^3},\qquad
 B\ge\frac{63\cdot61/112}{x_+^3-1}
 \ge\frac{549/112}{1-x_-^3} > A.$$

A second exact match now forces the entire positive support into the proposed field. This is a four-value theoretical bound, with no preselected target. A smaller n works if its rational inequalities pass. At T = 2027 the explicit fallback would reach index 12,162. Four oracle values can be extremely expensive. Spending two additional readings instead lets the observer restart the known-target design near the origin after the first pair proposes T. In fact $n=2m$ with $m=O(\log(2+T))$ suffices, since $x_+^m-x_-^m\ge2m/T$ while the envelope error decays exponentially and the normalized relative gap is increasing in m.

This corollary is a deduction after the run. It assumes exact comparison, including equality to an integer cube. An interval for C containing several admissible cubes must remain ambiguous. Even one surviving cube is only a candidate. Finite readings still require the error analysis above. The measured experiments used the frozen known-target design.
