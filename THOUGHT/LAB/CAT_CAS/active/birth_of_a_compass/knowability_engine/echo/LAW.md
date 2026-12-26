# What a new prime measures

**Knowability Engine E7 · Argument, counterexamples and proof boundary**

Research-Gate: diagnostic mathematical argument. No optimization or historical priority claim. [Experiment](REPORT.md) · [Previous dilation law](../scale/LAW.md)

## The setting

Fix an imaginary quadratic maximal order of fundamental discriminant $D<-4$, with ideal class group $C$. Count opposite nonzero vectors once in each primitive binary form. Each row $Z_c$ is the partial ideal zeta series in one class, with $Z_c=Z_{c^{-1}}$. Indeed elements of a representative ideal, up to its two units, parameterize integral ideals in the inverse class after norm rescaling. Take one row per inverse pair. Character waves are

$$
L_i(s)=\sum_{c\in C}\chi_i(c) Z_c(s),\qquad L_i=L_{\bar i}.
$$

The coefficient on a two-class row is $2\cos\theta$ and the principal coefficient is one. These are infinite series. All identities of Dirichlet series below hold in $\Re s>1$, and extend wherever the functions meromorphically continue. The **inequalities and decisions** use real $\beta>1$. Each $L_i(\beta)>0$ by absolute convergence and pairing split conjugate Euler factors. Inert factors have norm $p^2$ and ramified character values are signs.

At an odd good prime $p$, define $T_p$ on this row space by the sum of translations by the two prime classes if split, or zero if inert. Equivalently $T_p L_i=\lambda_{p,i}L_i$ with $\lambda_{p,i}$ the coefficient at $p$. All such actions commute. For a wave $F$ let $G_f$ denote the sum of its primitive index restrictions at order conductor $f$ with inherited weights. This is a particular intervention. Arbitrarily choosing a child form invalidates it.

## One depth versus two primes

Write $u=p^{-s}$, $\eta=(D/p)$ and $A_p=1+p u^2$. At first depth, the primitive index-$p$ sublattices are all lines modulo $p$ except the $1+\eta$ isotropic ones. A vector whose norm is a unit modulo $p$ lies on one surviving line. A vector divisible by $p$ lies on all $p-\eta$. Other vectors with norm divisible by $p$ lie on none. Thus the restriction is the sum away from $p$ plus $(p-\eta)u^2 F$. Removing the Euler factor on each character gives the away part $B=F-u T_pF+\eta u^2 F$. Therefore

$$
G_p=A_p F-uT_pF,\qquad G_{p^{e+1}}=B+p u^2 G_{p^e}\qquad(e\ge1).
$$

After the first step the form has rank one modulo $p$ and a single forbidden line. Unit-norm vectors are still counted exactly once. This proves the recurrence, including the distinction between the first and subsequent multiplicities. Every depth at this one prime is affine in its character response. In particular $G_{p^2}=A_p G_p+(\eta-p)u^2 F$ for **every** mixture. See [Patané's discriminant-change identities](https://arxiv.org/abs/1510.03882) and the [Lab's line count](../conductor/LAW.md).

For distinct good primes $p,q$ the corresponding line conditions are independent by the Chinese remainder theorem. Restriction at one prime is an isomorphism modulo the other. The resulting wave has multiplier $(A_p-u\lambda_{p,i})(A_q-v\lambda_{q,i})$ on each character, with $v=q^{-s}$. For arbitrary linear combinations,

$$
W=F G_{pq}-G_pG_q
 =uv\left(F\,(T_pT_qF)-(T_pF)(T_qF)\right).
$$

Here multiplication between series is ordinary multiplication, hence convolution of coefficients. This cancellation removes both universal terms and isolates the interaction.

## Identity of functions, including signed waves

**Claim.** For any nonzero linear combination of folded rows, $W$ is identically zero exactly when $T_pF$ or $T_qF$ is scalar on $F$, meaning proportional to $F$ with a constant multiplier, possibly zero.

The folded rows are algebraically independent over the constants for this product. Subtract each row's coefficient at 1 and translate any proposed polynomial accordingly. Pick a nonzero monomial of least total degree $k$. Select $k$ distinct large rational primes, one for each occurrence of each designated row. Every primitive positive definite binary form represents infinitely many primes by [Cox, §9](https://www.math.utoronto.ca/~ila/Cox-Primes_of_the_form_x2%2Bny2.pdf#page=200). Outside $D$, a represented split prime occurs on only one folded row by unique ideal factorization. At their product, any contributing degree-$k$ term must put precisely one prime into each nonconstant factor. Only the chosen monomial contributes and gives a nonzero multiple from the assignments. Higher degrees cannot contribute. For $k=0$ just read index 1. This proves the claim of independence directly, compare [Pong, Corollary 4.6](https://www.impan.pl/shop/en/publication/transaction/download/product/91275#page=12).

Consequently a nonzero linear form $F$ in these variables is prime in their polynomial ring. If $W=0$, it divides $(T_pF)(T_qF)$, hence one factor, necessarily a constant multiple of $F$. The converse follows from commutation. Since the polynomial before the shift has degree at most two, a nonidentity has a coefficient witness at $pq$, $pqr$ or $pqrr'$ for distinct auxiliary representative primes. Their **number** is bounded here, their size depends on the field. This identity test alone does not justify a test at one point.

## A single real point and the exact companion rule

For $F=\sum_i w_i L_i$ with nonnegative weights define $b_i=w_i L_i(\beta)$, $x=\sum_i b_i$. Expanding gives

$$
(pq)^\beta W(\beta)=
\sum_{i<j} b_i b_j(\lambda_{p,i}-\lambda_{p,j})(\lambda_{q,i}-\lambda_{q,j}).
$$

Suppose the class number $h$ is an odd prime and $p$ splits in a nonprincipal class. That class generates $C$. Label the $N=(h+1)/2$ inverse character pairs so $\lambda_i=2\cos(2\pi i/h)$ strictly decreases, $0\le i<N$.

**Companion criterion.** Among different good primes $q$, the determinant at a given $\beta>1$ separates a single branch from *every* positive mixture of two or more folded branches iff $q$ splits in the same class up to inversion as $p$.

* A match makes the right hand side a sum of weighted squares. Division by $x^2$ gives the variance of $\lambda$ under probabilities $b_i/x$.
* An inert or principal $q$ acts by a constant. Every determinant vanishes.
* Any other split $q$ permutes the ordered grid, fixing the trivial mode. A nonidentity permutation reverses some pair, while a pair including the trivial mode remains concordant. The two two-mode mixtures give opposite signs. Interpolate their normalized weights. At an interior point at least two modes are present and the determinant is zero. This counterexample concerns unrestricted positive mixtures, without a weight floor.

The program computes this ordering test from the support of each prime and of the differences between coefficients at $p^j$ and $p^{j-2}$. The latter remove all split ideals divisible by both conjugate factors, leaving the two extreme powers in one folded class. No wave evaluation enters this part.

Only $x=F,\ y=G_p,\ z=G_{pq}$ need be measured for a match. The withheld coordinate is $v'=G_q=A_q x-(p/q)^\beta(A_p x-y)$. This imputation requires the matched action and the same pullback. A useful different contract gives direct parent coefficients instead. Then $a_{p^2}+1-a_p^2$ is the variance with the original weights when they sum to one. A prime-square **coefficient** and a prime-square **conductor** answer different questions.

## The cost of a reliable decision

Use $\beta=2$, $\sum w_i=1$, and require every occupied $w_i\ge1/h$. Since $\zeta(2)\le 1+1/4+\int_2^\infty t^{-2}dt$, comparison of the Euler product and its reciprocal gives $1/M\le L_i(2)\le M$, $M=49/16$. Adjacent grid gaps equal $4\sin(\pi/h)\sin((2i+1)\pi/h)$, at least $16/h^2$ by the chord bound. Put

$$
S_*=M(1+A_p+2/p^2)(1+A_q+2/q^2),\qquad
d_*=\frac{(16/h^2)^2}{(pqhM)^2 S_*}.
$$

For nonnegative readings with positive sum the exact maximum-coordinate distance to a singular real two-by-two matrix is
$$
d=\frac{|xz-yv'|}{x+y+v'+z}.
$$
For a positive determinant, decrease both diagonal entries and increase both off-diagonal entries by $d$. The two quadratic terms cancel and give determinant zero. At any smaller radius the diagonal entries remain positive since $d\le\min(x,z)$, and bounding the absolute off-diagonal product proves no perturbation can suffice. Swap columns for the other sign. Distance to a set is 1-Lipschitz. This distance is to **all** singular matrices. It need not be the distance to a realizable pure wave.

A mixture has $d\ge d_*$ from any occupied pair and the sum bound. For an absolute error $\epsilon=2^{-b}$ the completed packet error is at most
$\delta=\epsilon\max(1,|A_q-(p/q)^2 A_p|+(p/q)^2)$, here exactly $\epsilon$ as a bound since $q>p$. A negative determinant beyond error contradicts the model. Otherwise $d_{\rm obs}>\delta$ excludes a single wave and $d_{\rm obs}+\delta<d_*$ excludes a mixture. Retain both in the remaining region. At $2\delta<d_*$ this is decisive under the promise. The positive inputs stay positive there by the same Euler bounds and $A_p-2/p^2\ge7/9$. An arbitrarily small admixture removes any uniform positive separation for a fixed finite panel.

## A more general invariant, with a sharp limit

Fix real $\beta>1$. Restrict conductors to primes from one nonprincipal inverse class as above, allowing any powers. Let $K$ cap the number of **distinct** divisors that are primes. Include conductor 1. The entire record is equivalent to exactly the information in
$$m_j=\sum_i b_i\lambda_i^j,\quad 0\le j\le K.$$
Each multiplier is a polynomial of degree at most $K$ by the affine recurrence and coprimality. Conversely choose $K$ distinct representatives and use successive prefix products of lengths $0,\ldots,K$. The multiplier at length $j$ has leading coefficient $(-1)^j\prod_{\ell\le j}p_\ell^{-\beta}$. The change of basis is triangular and invertible. Thus even infinitely many higher powers at the same fixed primes add no moments. Inversion can be extremely ill conditioned.

For $1\le r<N$, the sharp cap that separates exactly $r$ occupied modes from more in the **arbitrary positive mass** model is
$$K_{\min}=\min(2r,N-1).$$
For the upper bound, $(m_{i+j})_{0\le i,j\le r}$ is a Vandermonde matrix times a positive diagonal times its transpose. Its rank is the smaller of the support size and $r+1$. Alternatively invert the known $N$-node grid at order $N-1$. The moment step is classical, compare [Prony reconstruction](https://numdam.org/articles/10.5802/smai-jcm.53/).

For sharpness take $J=\min(2r+1,N)$ distinct ordered nodes $t_i$. The signed masses $1/\prod_{j\ne i}(t_i-t_j)$ annihilate all powers through $J-2$ by taking the leading coefficient in Lagrange interpolation. Their signs alternate. Split the two sides into sizes $a=\lfloor J/2\rfloor$, $b=\lceil J/2\rceil$. Add the same positive masses to **both** on $r-a$ nodes of the second support and $r+1-b$ nodes of the first. These choices fit since $J\ge r+1$. The sizes are now exactly $r,r+1$. All moments through $K_{\min}-1$ still agree. Divide each mass by its positive $L_i(\beta)$ to get genuine class-character combinations.

This sharp lower bound allows a common normalization of $m_0$. Fixing the **original** sum $\sum_i w_i=1$ adds a constraint involving $1/L_i(\beta)$, and the experimental minimum weight adds another. The lower bound is not asserted for that smaller set. The upper bound survives. At composite class number a prime action can merge distinct characters, in which case the rank counts distinct responses. Complex phases or signed combinations can also destroy positivity.

## After the experiment · What fixing the original total can buy

This extension was derived **after** the frozen run. It assumes exact observations with known field, known $\beta$ and the class-character grid including $L_i(\beta)$. Allow arbitrarily small positive occupied weights. Require $\sum_i w_i=1$. Let $M_r=\min(2r+1,N)$. Then the minimum cap is one of
$$
K_{\rm norm}\in\{M_r-2,M_r-1\}.
$$
**Exactly one test decides which.** Form the matrix with columns
$$
c_i=(1,\lambda_i,\ldots,\lambda_i^{M_r-2},g_i)^T,\qquad g_i=1/L_i(\beta).
$$
Use the smaller cap precisely when no convex hull of one to $r$ columns intersects the convex hull of the complementary columns. The final coordinate expresses $\sum_i g_i b_i=1$. This is extra information with no new conductor. Knowing $m_0$ alone did not supply it.

To see the criterion, consider the columns at any fixed cap. If an $r$-branch and a larger mixture are indistinguishable, subtract their effective masses, separate the signs and divide by the common positive mass on either side. The first coordinate forces these masses to agree. The positive side is contained in $r$ columns and has size at most $r$. At order $M_r-2$, when $M_r=2r+1$, neither side can have fewer than $r$ nodes. Otherwise the polynomial vanishing at the smaller side, squared, has degree at most $2r-2$ and separates the two sides. When $M_r=N$, any dependence uses every column because the power rows have full rank on any $N-1$ nodes. Its coefficients alternate by the Lagrange formula. Thus a dependence has a side of size at most $r$. Here the smaller cap works precisely when the square matrix is nonsingular.

Conversely, a dependence with a sign side of size $a\le r$ and disjoint opposite side of size $b\ge1$ suffices for failure. Add a common positive measure at all nodes of the first side. The second side now covers the union. If $a+b<r+1$, include $r+1-a-b$ new nodes on both sides. The first side still has at most $r$ nodes. Add common masses at enough of the remaining second-side nodes to bring the first side to $r$. The second support stays strictly larger. Rescale by the common positive $g$-mass. The extra row and all moments are preserved under this operation.

At $M_r-3\ge0$ the matrix on any $M_r$ nodes has fewer rows than columns. Its null vector has both signs and the smaller side has size at most $\lfloor M_r/2\rfloor\le r$. The construction above proves failure. For $M_r=2$ there is no cap below zero. The upper bound follows from the unnormalized case.

When $M_r=N$, the smaller cap works for all $\beta>1$ outside a discrete exceptional set. The determinant expanded along the final row is a nontrivial linear combination of $1/L_i(\beta)$. These reciprocal series are independent over constants. At good split primes their coefficients are the negatives of the character sums on an inverse pair. Primes in every folded class exist, and the symmetrized characters are independent by finite character orthogonality. This argument uses all prime classes analytically, even though the measurements are along one. Thus the real-analytic determinant cannot vanish identically. This does not certify any specific $\beta$ or conditioning margin. For $r=1$, the test is particularly concrete. A pure point $(\lambda_i,1/L_i(\beta))$ lying in the convex hull of the others is exactly what permits an indistinguishable normalized mixture on the first two readings.

## Computational status

[Lean](Echo.lean) checks the determinant cancellation, imputation after clearing denominators, the arbitrary finite weighted variance identity, the alternating corner, depth recurrence implication and integer separation logic. [FormalGen](kernel.json) checks the locked statements and records axioms. The real distance estimate, prime representation, Euler bounds, arithmetic interpretation, sharp moment cap and numerical source remain written arguments or computations. Sol reviewers checked the support and normalization arguments. This is a proposed synthesis of known ingredients. The literature check establishes no priority.
