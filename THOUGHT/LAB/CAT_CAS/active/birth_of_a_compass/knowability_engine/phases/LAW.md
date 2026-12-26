# E25 · What a phase rotation can identify

Research-Gate: diagnostic conditional theory. The observed failures stand.

[Experiment](REPORT.md) · [Protocol](PLAN.md) · [Reader](phase25.py) · [Forecast](forecast25.py) · [Lean](Phase.lean)

## Why the waves rotate onto lines

Use $s=\tfrac12+it$. For the primitive real quadratic character of odd prime conductor $q$ put $a=(q-1)/2\bmod 2$ and
$$H_q(s)=(q/\pi)^{(s+a)/2}\Gamma((s+a)/2).$$
The completed function has root number $+1$ for either parity. Hence $H_q(s)L_q(s)$ equals its conjugate on the critical line. See [NIST DLMF §25.15](https://dlmf.nist.gov/25.15) for the primitive functional equation and [Kowalski's lectures](https://people.math.ethz.ch/~kowalski/lectures.pdf#page=8) for the real quadratic case. For a nontrivial class character of a field of discriminant $-d$ used here, take
$$H_d(s)=(\sqrt d/(2\pi))^s\Gamma(s).$$
The paired character has real coefficients and the same reality property by [the theta argument in E19](../critical/LAW.md). The class functions of the same discriminant have the same phase. At a zero the constraint is still valid, but contributes no preferred direction.

These are identities of infinite functions. For numerical work [the source](waves25.py) uses FLINT Dirichlet values and [the E19 Bessel expansion](../critical/source.py) with an explicit tail added to the ball. At both endpoint heights it checks a Hurwitz sum for each active Dirichlet character and a [split theta sum](../critical/holdout.py) for each active class mode. Those checks share arithmetic conventions and the ball library. They do not give two independent implementations of every primitive.

## How a collection of anonymous mixtures reveals a hidden subspace

Take $n$ linearly mixed columns $Y=L W$, with heights indexing rows. Each column of $W$ is a probability vector and $W$ is real and invertible. For each candidate phase $g$, rotate by $D_g=\operatorname{diag}(H_g/|H_g|)$ at the observed heights, then form $R_g=\Im(D_gY)$. Write $I_g$ for the hidden indices with that phase, $m_g=|I_g|$ and $E_g$ for the diagonal projection onto their coordinates.

For $i\in I_g$,
$$R_g W^{-1}e_i = \Im(D_g L e_i)=0.$$
The $m_g$ vectors on the left are independent. If a verified minor proves $\operatorname{rank}R_g\ge r_g$, every admissible source has $m_g\le b_g=n-r_g$. A true inventory must sum to $n$. Consequently

* $\sum b_g<n$ excludes the stated model.
* $\sum b_g=n$ forces all $m_g=b_g$ and all ranks equal their verified lower bounds, **conditional on existence**. Each exact kernel is precisely $W^{-1}\operatorname{im}E_g$.
* $\sum b_g>n$ can leave slack. A single spare dimension does not prove multiple actual inventories exist.

The inventory count in the reader is $[x^n]\prod_g (1+x+\cdots+x^{b_g})$. This counts integer solutions of the capacity inequalities. It ignores further arithmetic exclusions and other joint constraints. Its base-two logarithm bounds the remaining Hartley entropy from above when a source exists. A rejected model has no such interpretation.

**Falsifier.** At 15 heights the real matrix has only 15 rows for 16 columns. Every trial phase has a kernel even on arbitrary data. A small singular value in isolation is weak evidence. At a single height $t=0$ the real functions in this experiment would all point along the same line. With a singular mixing matrix even the inverse used above can disappear.

## Why the recovered blocks have a coordinate-independent meaning

Let $K$ concatenate bases for the exact kernels when the count saturates. Relabel the axes by block. Then $K=W^{-1}T$ with $T$ invertible and block diagonal. So
$$P_g=K E_g K^{-1}=W^{-1}E_g W,\qquad
\mathbf1^\top P_g=\mathbf1^\top E_g W.$$
The second equation uses column sums of one. It reads the total weight of a block in every original mixture. Multiplication by $Y$ yields $Y P_g=L E_g W$, the block's contribution to each wave. These generally oblique projectors obey $P_gP_h=\delta_{gh}P_g$ and sum to the identity. Changing mixture coordinates by an invertible $B$ sends $P_g$ to $B^{-1}P_g B$. The normalization covector transforms too. A rotation or shear within a block changes its basis without changing these operators.

For a separate query $y$ choose a nonsingular real row minor $A$ of the realified original $Y$, with the same rows $y_*$ in the query. The desired block masses are $M A^{-1}y_*$ where row $g$ of $M$ is $\mathbf1^\top P_g$. This identity presumes that the query is made of the same modes. Unknown out-of-menu queries are outside the test.

**Certification.** The SVD and pivoted QR choose candidates. An Arb preconditioned solve against the identity must enclose a finite inverse of the selected minor throughout the measurement box. Failure weakens the bound. With saturation, solving the independent pivot rows encloses the exact nullspace basis in free coordinates. All downstream solves operate on ball enclosures. The recorded center and radius use integer units $2^{-68}$ with an outward allowance. A predicted answer is emitted only if its entire error fits $2^{-16}$. The [audit](audit25.py) tests containment against a fresh evaluation. Mere overlap of approximate answers would be insufficient.

## The exact geometry of what the totals forget

Let the retained record be only exact block masses $m=(m_g)$, now using $m_g$ for **mass** rather than mode count. With arbitrary nonnegative normalized states its fiber is a product
$$F_m=\prod_g m_g\,\Delta^{|I_g|-1}.$$
Its dimension is the sum of $|I_g|-1$ over positive blocks. With strict positivity take its relative interior. The two extreme values for a linear question $c$ are attained on the closure by putting each block's weight on its cheapest or most expensive coordinate. Thus
$$\operatorname{width}_m(c)=\sum_g m_g\big(\max_{i\in I_g}c_i-\min_{i\in I_g}c_i\big).$$
Equivalently this is the support function of $F_m-F_m$. The coordinate-free quantity is the range of the question over the compatible states. It is unchanged when both the states and the covector are transported. A question constant inside each positive block is free after the totals are known. Any other one has nonzero exact width. For tolerance $\epsilon$ an interval of length $w$ needs $\max(1,\lceil w/(2\epsilon)\rceil)$ radius-$\epsilon$ intervals. This is a covering number for a continuum, distinct from the entropy of a probability distribution.

**A new consequence for the question cube.** At a uniformly chosen sign corner of $[-1,1]^n$, a block of size $k$ is constant in just $2$ of its $2^k$ sign assignments. Therefore
$$\mathbb E_c\,\operatorname{width}_m(c)=2\sum_{g:m_g>0}m_g(1-2^{1-|I_g|}).$$
The fraction of corners with exactly zero width equals $2^{-\dim F_m}$. A three-dimensional fiber keeps one eighth of sign corners exact. The arithmetic responses need not be uniform sign corners. The mixed panel retained 22 of 64 prime questions on positive blends. Replacing the attainable prime questions by a uniform random cube would change the problem.

**Which ambiguity is real?** Abstractly a within-block change $W'=T W$, $L'=L T^{-1}$ preserves the raw waves and the reality constraints whenever $T$ is real block diagonal, invertible and column stochastic and the new weights remain admissible. Small positive mixing within a repeated block gives examples. This establishes a gauge freedom for the weaker phase equations. The transformed basis can violate the Euler or character laws. Likewise the two endpoint states above agree on the totals and can give different raw waves. The full-template test demonstrates that distinction on the actual observations.

## Proof scope

[Six checked implications](kernel.json) cover summation of capacities, equality under saturation, rejection under a shortfall, transport, total mass and the factorization identity under a change of basis. FormalGen checked the frozen statements and rejected a mutated conclusion. The phase identities, rank argument, interval library, class conventions, acquisition and numerical scores are outside those Lean statements.
