# Two gas harmonics expose an index change

**Knowability Engine · E2 · 26 December 2026 UTC**

Research-Gate: diagnostic exact arithmetic, independent counts and analytic proof. No tuning or deployment claim.

The first [Epstein experiment](../epstein/REPORT.md) showed that reading more shells of one lattice could postpone a distinction arbitrarily. This follow-up asks what changes if we can measure the companion lattices too.

For the class-character waves below, let $a_n$ be the Dirichlet coefficients with $a_1=1$. Form the number

$$
K_p=a_{p^2}-a_p^2 .
$$

**Summing the primitive index-$p$ restrictions shifts $K_p$ by exactly $p$.** All coefficients at indices coprime to $p$ stay identical. At a split prime 2 the two possibilities have $K_2=-1$ and $K_2=+1$. This is a diagnostic of a specific change of lattice access. Without the eigenmode and restriction assumptions a measured value has no unique interpretation.

## A concrete case at discriminant −23

The principal form is $Q=x^2+xy+6y^2$. It has exactly the same odd normalized data as $R=x^2+23y^2$. The raw series of $Q$ has $a_2=a_3=0$ but $a_6=2$. Treating all its coefficients as a single ordinary Euler product already fails.

The parity sublattices of $Q$ yield another form $H=2x^2+xy+3y^2$ after division by two. Following the same rule from $H$ closes the system. With row order $Q,H$ the matrix of even directions is

$$
T=\begin{pmatrix}0&2\\1&1\end{pmatrix}.
$$

The normalized left eigenrows are $(1,2)$ and $(1,-1)$. The second gives a nontrivial arithmetic wave. In what follows $B_F$ is **one half of the unnormalized representation series**, including for forms with no representation of 1.

$$
F=B_Q-B_H,\qquad
G=B_R-B_{3x^2+2xy+8y^2}=(1+u+2u^2)F,\quad u=2^{-s}.
$$

The underlying weight-one form for $F$ is the classical $\eta(z)\eta(23z)$, described in [Zagier, Elliptic modular forms and their applications, Proposition 14](https://www.its.caltech.edu/~matilde/Zagier123ModularForms.pdf#page=43). The full $F$ is an eigenmode. $G$ carries a modified local factor. These are not distinct primitive cuspidal representations agreeing away from 2.

| Series | $a_2$ | $a_3$ | $a_4$ | $a_6$ | $a_8$ | $K_2$ |
|---|---:|---:|---:|---:|---:|---:|
| Original mode $F$ | −1 | −1 | 0 | 1 | 1 | −1 |
| Restricted sum $G$ | 0 | −1 | 1 | 0 | −1 | +1 |

Even though the raw principal form first separates from its rival at 6, the signed combination detects a change at 2. Measuring the **full vector** at 2 already suffices for these examples. Eigenmode construction buys a uniform scalar identity, not a demonstrated saving in read cost.

## What the constructor actually recovered

[Protocol](PLAN.md) · [Constructor](derive.py) · [Predictions](geometry.json) · [Independent audit](audit.json)

The starting quadratic form, the index-two operation and the counting recurrence are supplied. The program enumerates the three sublattices of index two, divides out the common coefficient when possible, and reduces the forms up to orientation. It follows newly discovered neighbors until closure. Only the stopping check enumerates all reduced forms of that discriminant. The program receives no catalog of companion forms, class numbers, coefficient measurements or eigenvalues. This stage uses more structural information than the anonymous odd transcript of E1.

Write $A(n)$ for the vector of half-counts on the original forms. Each of the two isotropic directions at 2 contributes a neighbor with norms doubled. Their intersection consists of vectors divisible by two. The third sublattice contains the odd-norm vectors and the same intersection. Thus

$$
A(2n)=T A(n)-A(n/2),\qquad
G(n)=A(n)-T A(n/2)+2A(n/4),
$$

where nonintegral arguments mean zero. [The checker](check.py) uses independent sign-orbit counts through 256 and compares all nine powers $2^0$ through $2^8$ against the generated geometry. The file digest was fixed before running the checker. This was a local mathematical check without a separate preregistration commit.

| Discriminant | Classes reached up to inversion | First principal difference | First raw failure of coprime multiplication | Decision |
|---|---:|---:|---|---|
| −23 | 2 of 2 | 6 | 2 × 3 | complete |
| −47 | 3 of 3 | 12 | 2 × 7 | complete |
| −71 | 4 of 4 | 18 | 2 × 9 | complete |
| −231 | 4 of 8 | 58 | ungraded | abstain on global identification |

On each complete case, the first column $e=A(1)$ generates an integral basis $e,Te,\ldots,T^{d-1}e$ of determinant $\pm1$. Express $A(n)=P_n(T)e$. Every normalized left eigenrow then reads $P_n(\lambda)$, so we can check all eigenvalues simultaneously in integer arithmetic. All 277 nontrivial coprime pairs of product at most 256 per case obeyed multiplicativity for both original and restricted channels. The raw principal series failed in each case. Removing a back edge broke the power-2 prediction in every case. At −231 the recurrence still holds on reached classes. It does not supply the missing four.

The common arithmetic explanation is the [ideal-class correspondence and character transform](../../automorphic_instruments/hidden_euler/LAW.md). A split direction translates an ideal class by the prime class or its inverse. A class character makes those translations scalar. The principal class generates the observed orbit under these moves. When a proper orbit closes, global mode identification requires more access.

## The invariant for general primes

Use an imaginary quadratic field of fundamental discriminant $D<-4$, its maximal order, and the normalized wave $F$ from an unramified ideal class character. Use the standard ideal norm forms, counting each vector with weight one half and weighting the proper classes by the same character. Identify inverse classes only after adding their weights. Write $\chi=\chi_D(p)$ for the quadratic character, $u=p^{-s}$, and $\lambda=a_p$. The original local factor is $(1-\lambda u+\chi u^2)^{-1}$. Indeed the two split ideals have reciprocal weights, an inert prime contributes norm $p^2$, and a ramified prime contributes one ideal with weight $\pm1$.

Each index-$p$ sublattice is the inverse image of a projective line modulo $p$. Retain every line on which the quadratic form is nonzero away from zero and **sum** the resulting series. There are $p-\chi$ such lines. The split norm has two isotropic lines, an inert norm none, and a ramified norm one. This also holds at 2 by the three residue directions or the quadratic algebra modulo 2. Each ideal is locally free of rank one, so this count is the same across the ideal classes.

* If $p\nmid n$, every representing vector belongs to exactly one retained line.
* If $p\mid n$ but $p^2\nmid n$, no vector belongs to a retained line.
* If $p^2\mid n$, the retained contributions come exactly from vectors divisible by $p$, each counted $p-\chi$ times.

Consequently $G_p=F^{(p)}+(p-\chi)u^2F$, where $F^{(p)}$ keeps only the terms prime to $p$. By the local factor,

$$
G_p=(1-\lambda u+p u^2)F,\qquad K_p(F)=-\chi,\qquad K_p(G_p)=p-\chi .
$$

The termwise proof holds for $\Re s>1$ and the identity continues meromorphically. On $s=1/2+it$ the multiplier is $u(2\sqrt p\cos(t\log p)-\lambda)$. In this model a new family of critical-line zeros can come entirely from the restriction. Wherever the base function is finite, a multiplier zero forces a zero of the product. Recovering the local factor is essential before interpreting nodes as intrinsic to the original wave.

### Precision and access

For a split prime 2, the original pair of coefficients is $(\lambda,\lambda^2-1)$ and its transferred pair is $(0,1)$. Thus

$$
\max(|\lambda|,|\lambda^2-2|)\ge1 .
$$

If $|\lambda|<1$, the second gap exceeds one. Equality is attained at $\lambda=\pm1$, including the −23 mode above. For errors bounded separately on the two **projected** coefficients, radius strictly below $1/2$ guarantees separation. At $1/2$ the midpoint at $\lambda=-1$ is compatible with both. Use distances to the two possible sets for noisy data. The exact nonlinear statistic need not be used as a noisy threshold.

A weighted sum of raw observations with weights $w_i$ can amplify independent bounded errors by $\sum |w_i|$. The −23 difference already involves two lattices. At larger primes $G_p$ sums multiple restrictions per class. This experiment does not provide those readings for free. The transfer changes what the observer can access. It cannot invalidate the one-lattice impossibility in E1.

## Measurements and verification

[Independent enumeration at −23](transport.py) checked every prime from 2 through 31, including the ramified prime 23. Every nonzero line was constructed explicitly. Coefficients through $\max(64,p^2)$ agreed with the predicted factor, and [all eleven shifts](transport.json) were exactly $p$. These are follow-up theorem checks. Only the index-two cases were specified in the original plan.

[CatOS gas extraction](gas.py) used the same logarithmic derivative routine as the CatOS arithmetic oracle. For $L(n)$ the Dirichlet coefficients of $-F'/F$, $L(p)/\log p=a_p$ and $L(p^2)/\log p=2a_{p^2}-a_p^2$. Thus

$$
K_p=\tfrac12\left(\frac{L(p^2)}{\log p}-\left(\frac{L(p)}{\log p}\right)^2\right).
$$

Only these two entries reached the decoder. The largest absolute error among the recovered values and shifts was $3.56\times10^{-15}$ or less. This is a consistency check on exact arithmetic sources. It assumes resolved harmonics. It gives no guarantee about recovering two unknown harmonics from a short noisy gas trace.

[FormalGen and Lean](Signature.lean) verified four algebraic statements including the defect, the split-2 separation and disjoint error intervals under the local equations. The kernel does not establish the class-field correspondence or the derivation of the recurrence. Sol independently proposed the −92 transfer and the parameter-free defect at 2. The general-prime summation and its tests were added here.

Run `bash replay.sh` in this directory. One local replay took 11.24 seconds wall time, 6.33 seconds user CPU, 1.03 seconds system CPU and 498448 KiB peak reported RSS, excluding the separate E1 run, reasoning, reviewer calls and Git. No performance or priority claim is made.
