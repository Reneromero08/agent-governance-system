# What one field forces, and what its prime average retains

[E13 measurements](REPORT.md) · [Frozen question](PLAN.md) · [Lean statements](Peak.lean)

The finite construction is a decision test. The limiting construction below recovers an amount. The second argument emerged after the test was frozen. It makes no finite convergence prediction and carries no priority claim.

## 1. Normalize the instrument

Let $K_d$ be the imaginary quadratic field with fundamental discriminant $-d$, $d>4$. For a finite-order ideal class character $\chi$ of its maximal order, let

$$
L_d(s,\chi)=\sum_{\mathfrak a\ne0}\chi([\mathfrak a])N\mathfrak a^{-s}
           =\sum_{n\ge1}a_{d,\chi}(n)n^{-s}.
$$

The sum is over integral ideals. At an unramified rational prime $p$ the ordinary coefficient is zero if inert and $\chi([\mathfrak p])+\overline{\chi([\mathfrak p])}$ if split. Conjugation takes an ideal class to its inverse. Thus every response lies in $[-2,2]$, including at ramified primes where there is one term. At a split prime represented by the principal norm form, **every** character gives 2. For $p>d$ the test is $4p=z^2+dy^2$, $z\equiv dy\bmod2$. Equivalently $p$ splits completely in the Hilbert class field $H_d$. See [Oh, Algebraic Number Theory, §16](https://www.math.columbia.edu/~gyujinoh/Spring2024/ANT.pdf#page=151).

Use the linear signal $F(s)=\sum_j w_j L_{d_j}(s,\chi_j)$ with $w_j\ge0$, $\sum_j w_j=1$. Its ordinary coefficients $a(n)$ combine linearly. A mixture generally has no such Euler product of its own. Taking the logarithm of a mixture would change the problem.

The control packets use a principal partial zeta function $C_1$ minus the partial series $C_g$ of a nonidentity class. For $h$ classes, orthogonality and $C_g=C_{g^{-1}}$ give

$$
C_1-C_g=h^{-1}\sum_\chi(1-\Re\chi(g))L_d(s,\chi).
$$

The weights are nonnegative and sum to one. The trivial term vanishes. Each of the four prime discriminants used here has odd class number, hence no nontrivial real character. Each ideal corresponds to two opposite representing vectors. The folded representation counts use one of them. These are entire arithmetic series specified by their classes, even though the program reads only finitely many coefficients.

## 2. A finite decision with a gap

For each candidate $T$, collect primes $P_T$ represented by its principal form. Demand that for every other allowed field $d$ at least one of those primes is inert there. Put $k=|P_T|$ and $\delta_T=\sum_{d_j\ne T} w_j$. Then

$$
\boxed{2\delta_T\ \le\ S_T=\sum_{p\in P_T}(2-a(p))\ \le\ 4k\delta_T.}
$$

Each target mode costs zero. A foreign mode costs at least 2 at its inert witness, costs a nonnegative amount everywhere and costs at most 4 per prime. Sum with the positive weights. Consequently $S_T=0$ exactly when the full support belongs to $T$. This proof allows real characters as well. It also shows why a wrong choice of probe can be expensive. Only a response at the common extreme makes a single drop irreversible under positive mixing.

For an observed score $\widehat S$ with per-reading error at most $\epsilon$, the resulting bounds are

$$
\max\{0,(\widehat S-k\epsilon)/(4k)\}\le\delta_T
\le\min\{1,(\widehat S+k\epsilon)/2\}.
$$

A positive lower bound excludes purity. A small positive upper bound still admits a mixture. If the foreign field lacks an inert witness and every other split response is freely allowed in $[-2,2]$, filling all its channels with 2 mimics the target. This is necessity in the supplied **interval model**. The allowed phases of actual characters may prevent the mimic.

## 3. Why a finite cover exists

Write $M$ for the size of a finite public catalogue in $U/2<d\le U$. Suppose $K_d\subseteq H_T$. Transitivity of discriminants applied to each of the two quadratic subfields gives
$$
T^{[H_T:K_T]}=|\mathrm{disc}(H_T)|
=d^{[H_T:K_d]}\,N_{K_d/\mathbb Q}(\mathfrak D_{H_T/K_d})
$$
with $\mathfrak D$ the relative discriminant ideal. The first equality uses unramifiedness. Equal exponents imply $d\mid T$, impossible for two distinct magnitudes in the open dyadic band. See [Conrad, Transitivity of Discriminants](https://math.stanford.edu/~conrad/154Page/handouts/transdisc.pdf).

The Hilbert class field is Galois over the rationals, since conjugation preserves the maximal unramified abelian extension. Conditional on splitting completely in $H_T$, a rational prime is inert in the disjoint quadratic $K_d$ with density $1/2$ by [Chebotarev, Theorem 28.9 in Sutherland's notes](https://math.mit.edu/classes/18.785/2019fa/LectureNotes28.pdf#page=6). Exclude any finite set of bad or small primes. In the finite compositum, sample $k$ independent uniform elements fixing $H_T$. Each rival survives with probability $2^{-k}$, even if the rivals' signs within a draw are dependent. Hence $(M-1)2^{-k}<1$ suffices. Each resulting conjugacy class has prime representatives. For this catalogue 12 suffice by existence, with no bound on their address. The finite audit found 7 to 9 below its cap.

There is a separate existence argument for the entire catalogue. A uniform draw in the full compositum witnesses a particular ordered pair with probability $1/(4h_T)$, where $h_T=[H_T:K_T]$. Thus $m$ common addresses suffice whenever $M(M-1)\exp(-m/(4\max_T h_T))<1$. Neither argument prices the search, the largest prime, or the precision needed at a physical sensor.

## 4. A field mass from a limiting prime average

**Claim and scope.** Now allow arbitrary imaginary quadratic maximal orders, still with nonreal class characters. Write $\mathcal P_T(X)$ for all rational primes at most $X$ splitting completely in $H_T$. For absolutely summable weights,

$$
\boxed{\lim_{X\to\infty}
\frac{1}{2|\mathcal P_T(X)|}\sum_{p\in\mathcal P_T(X)}a(p)
=\sum_{j:d_j=T}w_j.}
$$

For positive normalized signals the right side is the fraction of the signal's weight in that field. For signed or complex weights it is a sum with cancellation. The proof uses finite Galois representations, ordinary Chebotarev and a uniform bound. The [global class field theory notes](https://math.mit.edu/classes/18.785/2019fa/LectureNotes28.pdf) supply reciprocity and the density theorem.

**Step A.** For a single character of order $m>2$, let $L/K_d$ be the cyclic extension cut out by $\chi$ in $H_d$. Conjugation acts by inversion and has order two. Thus $L/\mathbb Q$ has dihedral group of order $2m$. On the two basis vectors, rotations act by $\operatorname{diag}(\chi,\chi^{-1})$ and a reflection interchanges the vectors. This is faithful and irreducible because the rotation eigenvalues differ for a generator. The Frobenius trace is the ordinary coefficient at every unramified prime, by the split and inert formula. This explicitly identifies the representation used in the argument.

**Step B.** In $G=\operatorname{Gal}(LH_T/\mathbb Q)$ put $N=\operatorname{Gal}(LH_T/H_T)$. Average the trace over rational primes splitting completely in $H_T$. These are precisely the Frobenius classes in $N$, up to finitely many ramified primes. Chebotarev weights each class by its size, so the conditional mean is
$$
\operatorname{tr}\left(|N|^{-1}\sum_{g\in N}\rho(g)\right)=\dim V^N.
$$
Indeed, translation by any element of $N$ leaves the sum unchanged, and averaging fixes each invariant vector. Normality makes this subspace $G$-stable. Its dimension is therefore zero or two, with two exactly for $L\subseteq H_T$.

**Step C.** Containment is automatic for $d=T$. Conversely, a containment gives a surjection from $\operatorname{Gal}(H_T/\mathbb Q)$ onto the nonabelian dihedral group above. The image $A$ of $\operatorname{Gal}(H_T/K_T)$ is abelian of index two. The remaining generator acts on $A$ by inversion. If $A$ contains a reflection, its rotations must commute with that reflection and thus have order at most two. Every other element of $A$ is itself a reflection, so inversion acts trivially and the quotient would be abelian. Therefore $A$ is the rotation subgroup. Its preimage has index two and contains $\operatorname{Gal}(H_T/K_T)$, hence equals that subgroup. The fixed field is both $K_T$ and $K_d$. This rules out a second quadratic origin even for a dihedral group with other abelian subgroups of index two.

**Step D.** Sum the single-mode statements. For an infinite list, the error from deleting an arbitrary tail in the normalized average is bounded by its absolute weight uniformly in $X$, since $|a_{d,\chi}(p)|\le2$ including ramification. This gives the asserted limit without a uniform effective Chebotarev theorem. Real class characters are excluded here. For example, a trivial class character gives a positive average at another field's principal primes because simultaneous complete splitting has positive density.

**A finite consequence outside the band.** For one specified target and $J$ possible foreign nonreal modes, each normalized trace is at most 1 and its conditional mean is zero. Even without inert witnesses the fraction exactly equal to 1 is at most $1/2$, by the lower bound $-1$. Thus $J2^{-k}<1$ gives a finite separating list as above. For a uniform positive gap, the fraction strictly greater than $1/2$ is at most $2/3$. Taking $J(2/3)^k<1$ forces at least one raw response at most 1 per rival and hence $S_T\ge\delta_T$. Once again this does not bound $p$. A finite catalogue is crucial for this finite conclusion.

### Why a missing inert prime need not be fatal

For $T=35$, $4p=z^2+35y^2$ forces $p$ to be a square modulo 7 for $p>35$. Quadratic reciprocity gives $(-7/p)=(p/7)=1$. This is the frozen control for **inertness**, with no claim of nonreal modes in those two small fields.

The same obstruction holds for $155$ and $31$. Here both fields do admit nonreal characters. Reduced classes at $-155$ are represented up to conjugation by $(1,1,39),(3,1,13),(5,5,9)$ with multiplicities $1,2,1$. At $-31$ they are $(1,1,8),(2,1,4)$ with multiplicities $1,2$. At $p=41$ the first field's principal form takes 41 at $(1,1)$. In the second, $164-31y^2$ is never a square for $|y|\le2$, but $2x^2+xy+4y^2=41$ at $(1,3)$. A nontrivial class of a group of order three gives $2\cos(2\pi/3)=-1$ for either nonreal character. The two responses are 2 and $-1$, despite splitting in both fields. This is a worked deduction outside the benchmark.

## 5. The complex-plane access question

By partial summation the same limit holds if all contributing primes have weights $p^{-\sigma}$ and $\sigma\downarrow1$ from above, dividing by twice the weighted prime count. Indeed the centered partial sums are $o(|\mathcal P_T(X)|)$, and the denominator diverges by positive prime density. The bounded initial segment vanishes after normalization. This concerns a **restricted linear prime sum**. The ordinary value $F(\sigma)$ does not perform the restriction.

For $\sigma>1$, absolute convergence gives an explicit bridge to complex samples,
$$
a(p)=p^\sigma\lim_{R\to\infty}
\frac{1}{2R}\int_{-R}^{R}F(\sigma+it)e^{it\log p}\,dt .
$$
Only the matching frequency survives. The other terms have factors $\sin(R\log(p/n))/(R\log(p/n))$. Close addresses and the amplification $p^\sigma$ make the finite sensor problem substantial. For the benchmark these coefficients are granted exactly. A selective integral must pay its time window, samples, omitted terms and errors before it can claim the same decision.

## 6. What rounding destroys

Each partial-series difference here has integer prime responses in $[-2,2]$. For a pure packet $a$ and a substitution $a'=a+2^{-384}(b-a)$, every rational prime satisfies $|a'(p)-a(p)|\le2^{-382}<2^{-54}$. The pure reading is exactly centered on the fixed grid of step $2^{-53}$. Thus all rounded replies agree for every prime, even for a deterministic adaptive sequence of queries. The same holds conditional on any fixed random seed. This is a bound for separately rounded prime amplitudes with 53 fractional bits. A sensor combining amplitudes before rounding is a different experiment. Binary64 has a different absolute error near zero.

[FormalGen](kernel.json) checks the ordered-ring inequalities, a weighted expansion, the scaled integer bound and equal-input logic in Lean. The number-field theory, group proof, Chebotarev application, passage to the limit, analytic extraction and linkage to the executable arithmetic are mathematical or computational checks outside that kernel proof.
