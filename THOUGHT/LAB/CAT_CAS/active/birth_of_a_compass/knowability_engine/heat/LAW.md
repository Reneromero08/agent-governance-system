# A finite linear measurement that exposes support at one field

Research-Gate: diagnostic mathematics and a worked certificate. No optimization or priority claim.

[Experiment](REPORT.md) · [Frozen scope](PLAN.md) · [Implementation](reader.py) · [Formal scope](Heat.lean) · [Circle transfer](#6-a-second-domain)

## 1. Statement and access

Write $a(n)$ for the coefficients of a normalized positive finite sum of ideal-class series of imaginary quadratic maximal orders, as in [E11](../adaptive/LAW.md). Every weight is fixed across n. We can allow all **nontrivial** class characters in this argument, including nontrivial real ones. The constant character is excluded. The input consists of ordinary coefficients of the sum. The output concerns the set of discriminant magnitudes occupied by its components. Several modes in one field count as one field.

**Bounded-band claim.** Suppose every discriminant magnitude $d$ belongs to $[U/2,U]$ and exceeds 4. For each admissible T in that band there is a rational linear functional on the first
$$N=O(U^{3/2}(\log U)^3)$$
coefficients which is exactly zero on all modes at T and strictly positive on every mode from every other field in the band. Its construction uses the public bound and the target lattice classes alone. The gap on each foreign mode is at least a constant times $U^{-2}$ after scaling. Thus the sign decides support at T with exact coefficient arithmetic and exact comparison. The same prefix permits a pilot observation which identifies the only possible T, if one exists.

This is a sufficient prefix length. We make no lower bound or priority claim. Neither a uniform bit bound on the measured coefficients nor cheap access to such a long prefix follows. An arbitrarily small foreign component can make the score arbitrarily close to zero. The exact result includes no finite-precision assertion about deciding purity.

**Important separation.** The implementation freezes the repair addresses at $n\le128$ and only proceeds with full row rank there. The general construction in §5 allows all n through N and needs only a basis of the actually observed column space. The frozen pilot deliberately retained its abstention. The general rank argument was worked out during this study and is distinct from the numerical result.

## 2. Reflection from ordinary coefficients

For one mode put $h_d(t)=\sum_{n\ge1}a_d(n)e^{-nt}$. For an integral binary form with discriminant $-d$, include the origin and both signs of each nonzero vector in the full theta series. Poisson summation sends the inverse binary Gram matrix to a quarter-turn conjugate of the original matrix divided by its determinant. With the present time convention this yields the factor $2\pi/(t\sqrt d)$ and reciprocal time $4\pi^2/(dt)$. In a nontrivial class character sum the origin cancels. The two signs give the usual half-lattice count, since the unit group has order 2. Hence
$$ h_d(t)=\frac{2\pi}{t\sqrt d}\ h_d\left(\frac{4\pi^2}{dt}\right). $$
For background see the [binary theta correspondence](https://mast.queensu.ca/~kani/papers/2013K.pdf#page=2). Conjugate ideal classes have the same counts, so all ordinary mode coefficients are real.

Take $A\ge1$. For the actual mixture h form two hot observations
$$ t_j=\frac{4\pi^2}{jAU},\qquad
 H_j=\frac{2\pi}{jA\sqrt U}\ h(t_j),\qquad j=1,2. $$
For one component, $x=U/d\in[1,2]$ gives $H_j=\sqrt{x}\,h_d(jAx)$. The linear observation on the mixture needs no actual d. For $u\ge A$ write
$$ h_d(u)=e^{-u}L_d^*(u),\qquad |L_d^*(u)-1|\le\epsilon=4e^{-A} $$
for $A\ge2$, by $|a_d(n)|\le\tau(n)\le n$ and the geometric sum. Here $L_d^*$ denotes a rescaled heat trace, not an analytic continuation.

The first leading value $q(d)=\sqrt{U/d}\exp(-AU/d)$ strictly increases with d. Adjacent log values differ by at least $(A-1/2)/U$ by differentiation in x and $|\Delta x|\ge1/U$. Thus for A a sufficiently large multiple of $\log U$, the intervals around $q(d)$ of relative width $\epsilon$ are disjoint even after a sufficiently small finite-prefix error. In the concrete band the extra absolute pilot tolerance is $2^{-200}$, while the minimum leading value is at least $e^{-48}$. A binary search locates the possible adjacent brackets. No compatible integer excludes every one-field explanation. Finding an integer only nominates it.

## 3. Why a tangent can expose a whole field

For a proposed T use $x_0=U/T$, $z=Ax_0$, $h_0=1-1/(2z)$ and $c=(h_0+1)/h_0$. The coefficient c is the ratio of the derivatives of the two leading hot coordinates in units centered on T. The infinite score is
$$ S_T=\frac{e^{2z}H_2-c e^z H_1}{\sqrt{x_0}}
             -e^{2z}h(2z)+c e^z h(z). $$
The last two cold observations are of the **same anonymous mixture** at times determined by T. Every contribution at T cancels by reflection, including its entire tail.

For one field put $r=e^{A(x_0-x)}$ and $q=\sqrt{x/x_0}$. The leading score is
$$p=c-1+q(r^2-cr).$$
When $r\ge c$, it is at least $c-1\ge1$. For $0<r<c$ use $\log(x/x_0)\le x/x_0-1$, so $q\le r^{-1/(2z)}$. The negative sign of $r^2-cr$ gives
$$p\ge f(r)=c-1+r^{h_0}(r-c),\quad f(1)=0,\quad
 f'(r)=(h_0+1)r^{h_0-1}(r-1).$$
Below one, integration gives $f(r)\ge(1-r)^2/2$. Above one, the factor $t^{h_0-1}$ on $[1,r]$ is at least $1/r$, giving $f(r)\ge(r-1)^2/(2r)\ge(1-1/r)^2/2$. Integer spacing therefore gives for $d\ne T$
$$p\ge\tfrac12(1-e^{-A/U})^2\ge \tfrac12(A/(A+U))^2.$$

One must control the error at the **actual component**. For $r\le2c\le6$ the multipliers $qr^2$ and $cqr$ are at most 36 and 18 by the logarithmic bound above. The two cold errors cost at most $4\epsilon$. For $r>2c$, $qr[(1-\epsilon)r-(1+\epsilon)c]$ is positive when $\epsilon<1/3$, and the cold part is at least $c-1-4\epsilon$. Thus uniformly off target,
$$ S_T\ge \tfrac12(A/(A+U))^2-58\epsilon.$$
At $U=8192,A=24$ this exceeds $4.2577\times10^{-6}>2^{-18}=\gamma$. The exact score is linear, so the bound multiplies the total foreign mass. This is stronger than separating a particular chosen pair of mixtures.

## 4. From analytic identity to an exact rational score

### Finite approximation

Write $W$ for an approximation to $S_T$ by rational weights applied to the first N coefficients. Suppose the error on **each** nontrivial mode is at most $\delta$. In the replay $N=2^{21}$, $B=2^{320}$, and $\delta=2^{-104}$. Let $\beta=t_2$, $u=e^{-\beta}$, $v=e^{-A}$ and $L=4e^{4A}$, an upper bound on each multiplier of a heat sum. A tail after m for a kernel with ratio q is bounded by
$$ T_m(q)=q^{m+1}\left(\frac{m+1}{1-q}+\frac{q}{(1-q)^2}\right). $$
The hot sums run through N and the cold sums through 8. Rounding heat powers for a block and an offset separately and truncating their product incurs at most $3/B$ per weight. The multipliers are enclosed to $1/B$. All powers are at most one. Thus the total per-mode error is at most
$$ 2L(T_N(u)+T_8(v))+
 \frac{4(3L+1)N(N+1)}{2B} <3.1\times10^{-39}<\delta.$$
See [the bound routine](kernel.py) and [receipt](decisions.json). This is still too large for testing **arbitrarily small** foreign mass directly.

### Construct the exact correction at T

Let $C_i(n)$ count integral ideals of norm n in one class, with $C_0$ the principal class. Fold inverses and let $b_n(i)=C_0(n)-C_i(n)$ for each other folded class. These are integer entries. Every difference series is itself a normalized positive combination of nontrivial character series. Indeed with class number h,
$$ C_0(n)-C_i(n)=\frac1h\sum_\chi (1-\Re\chi(i))a_\chi(n). $$
Real parts suffice since inverse classes give equal series. The weights sum to one by orthogonality. Conversely a nontrivial character has total coefficient zero on the class group. Subtract the principal partial series from each class in its Fourier expansion. This expresses the whole mode as a linear combination of the differences, counting both orientations where distinct. Thus killing these differences kills every target mode. Including nontrivial real characters in this intermediate argument is harmless even if only nonreal ones are admitted as inputs.

For addresses $n_1,\ldots,n_k$ let $M=[b_{n_1}\ \cdots\ b_{n_k}]$. In the full-row-rank case take a square nonsingular choice. Form the target residual vector $v_i=W(C_0-C_i)$ exactly in rational arithmetic. Each $|v_i|\le\delta$. Solve $M\alpha=v$ and define
$$ \widehat S_T(a)=W(a)-\sum_j\alpha_j a(n_j),\qquad
 K=\sum_j n_j\sum_i|(M^{-1})_{ji}|. $$
This functional vanishes **exactly** on every target mode and is at least $\gamma-(1+K)\delta$ on each foreign mode by $|a(n_j)|\le n_j$. For T = 4,643 the pivot addresses are 1, 3, 9, 17, 23 and 27. The determinant is 1 and $K=159$. Therefore the [saved rational functional](decisions.json) separates this field from all other fields in the promised band. It never enumerates witnesses from those fields.

### A genuine obstruction under the shorter calibration rule

For T = 8,171 the two reduced forms
$$ Q_1=15x^2+7xy+137y^2,\qquad Q_2=15x^2+13xy+139y^2 $$
satisfy $60Q_i=(30x+b_i y)^2+8171y^2$. Up to 136, $y=0$ is forced and both forms agree. Only the first represents 137. [Lean](Heat.lean) verifies these statements for all integer coordinates. The two corresponding normalized differences thus agree on the short prefix. The [exact calculation](audit.json) gives unequal rational W values with difference of absolute size about $8.10\times10^{-74}$. **No function of the first 128 coefficients alone** can equal the needed W correction on both packets. This is specific to the frozen W and correction interface. It does not preclude other tests that read different data or a different functional of the long prefix.

## 5. Uniform existence even if the prefix matrix has deficient rank

Here is the general argument. It does not require fitting a full-rank matrix of all target modes or knowing an index at which they become independent.

Let $M_N$ have all N columns $b_n$. Its rank is k. The vector v is literally $M_N$ times the vector of rational weights W. Hence it belongs to the column space. Select k independent columns and k rows making a nonsingular minor. Match v on those rows by rational inversion. Because restriction to those rows is injective on the column space, **all rows** match. For rank zero v is zero and no correction is needed. This proves the same cancellation as §4 with the minor's K. This choice of columns is available when the reader can address the whole prefix. The 128-address reader is more restricted.

The absolute determinant of a nonsingular integral minor is at least one. All entries have magnitude at most N. The permutation expansion bounds each cofactor by $(k-1)!N^{k-1}$, so $K\le k\,k!\,N^k$. The number of reduced classes at T is $O(\sqrt U\log U)$ by counting their leading coefficients $a\le\sqrt{T/3}$. Each such form provides an integral ideal of norm a in its own class, so the count is bounded by $\sum_{a\le\sqrt{T/3}}\tau(a)$ using elementary divisor counting. This also bounds k.

Take $A=C_1\log U$ for a sufficiently large absolute constant. The separation in §3 is at least an absolute constant times $U^{-2}$. All multipliers are polynomial in U and every hot time is at least a constant times $1/(U\log U)$. In the general argument take **all four sums** through N. Their truncation error is bounded by a polynomial in $U,N$ times $\exp[-c_1N/(U\log U)]$. Rational rounding can make the additional error equally small by choosing sufficiently many bits. For $N=\lceil C_2 U^{3/2}(\log U)^3\rceil$, the log of $1+K$ is $O(\sqrt U(\log U)^2)$ by the determinant bound. Taking $C_2$ sufficiently large makes $(1+K)\delta$ less than half the off-field bound. The same prefix easily resolves the pilot. Enlarge constants for small U as needed. This proves the stated uniform existence claim, including the margin.

The [Sturm bound](https://www.lmfdb.org/knowledge/show/cmf.sturm_bound) provides a classical comparison for distinguishing modular forms within a fixed space. Our argument uses a signed functional against a convex family across levels and only uses the target's matrix. We have not established an improvement over all existing results. The count is a bound on the highest coefficient address, not bit complexity, number of arithmetic operations or optimal sample complexity.

## 6. A second domain

On a circle take the heat trace with a half-period translation inserted, $g_d(t)=\sum_{k\in\mathbb Z}(-1)^k e^{-tdk^2}$. The scale d is a positive integer in the same band. Poisson summation shifts dual frequencies by half a period. Setting $t_j=\pi^2/(4jAU)$ gives
$$\frac{\sqrt\pi}{4\sqrt{jA}}g_d(t_j)
=\sqrt{x}\sum_{m\ge0}e^{-jAx(2m+1)^2}.$$
The leading pair is identical. After factoring the first exponential the remaining positive terms total at most $e^{-8A}/(1-e^{-8A})$. The same tangent applies. Subtract the target's own two predicted values here since each scale has one profile. The error allowances in §3 cover the target subtraction and the two actual responses. The same gap holds on every other scale. Each individual channel is monotone on the integer band by the leading gap and tail bounds, so an interior scale can be imitated with one reading. Both readings together expose it. The [transfer run](circle.py) tests two adjacent triples with separate direct and reciprocal sums. It does not test construction of a class-space correction in this simpler domain.

## Scope of verification

The [ten Lean statements](kernel.json) cover the factorization criterion for a correction, the two actual quadratic forms, a tangent identity, a first-channel mixture identity, preservation of a positive gap and finite aggregation. The analytic estimates, arithmetic span argument, general determinant bound and the link from the measured arrays to the proof remain outside the kernel. The proof above is offered for independent mathematical review. No assertion of literature priority or of physical observability at unlimited precision follows.
