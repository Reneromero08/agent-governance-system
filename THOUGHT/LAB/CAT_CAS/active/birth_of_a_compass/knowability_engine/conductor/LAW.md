# The information carried by anonymous prime columns

**E5 · Mathematical argument · 26 December 2026 UTC**

Research-Gate: diagnostic theory and explicit failure cases. No optimization.

Fix a negative fundamental discriminant $D<-4$. Let $f$ be a product of primes $p\ge5$ unramified in $D$, with repetitions allowed. The order is $\mathbb Z+f\mathcal O_K$, of discriminant $Df^2$. Here “conductor” always means the **order conductor**. A wave lifted to this order need not have primitive automorphic conductor $f$.

The experiment has two interfaces. Calibration supplies the incidence of one good split prime per inverse pair of classes, without the prime labels. Follow-up measurements return one specified bit of the total coefficient at an index chosen by the observer. Each bit can require summing many rows. Revealing the prime numbers, ordering, sample density, timing or cost of finding a witness changes the problem.

## Claims

1. From this calibration alone the observer can construct a rival sum for every parent, identical at **all** indices coprime to $f$. The hidden prime set can still be ambiguous.
2. Write $A_f(n)$ for the sum of the representation counts modulo simultaneous sign over all proper primitive classes, keeping both orientations when distinct. Then
   $$
   A_f(m^2)\equiv 1\pmod2\quad\Longleftrightarrow\quad
   p^e\nmid m\text{ for every }p^e\parallel f,\quad m\ge1.
   $$
   The same test works after weighting by any pulled-back class character of two-power order and reducing at a prime above 2. This includes nonreal weight-one modes.
3. If $f$ is the product of any subset of the $N$ admissible primes up to $X$, the number of distinct anonymous calibration records is $\exp(o(N))$ as $X\to\infty$. After calibration, even an adaptive observer using arbitrary yes/no questions needs at least $N-o(N)$ more bits in the worst case. Exactly $N$ square tests always suffice. This is a leading-order bound. For a finite prime list the gap can be large.

The first two statements have a direct derivation from the established class and local factor formulas. The third combines the observation model with a counting argument. I have not established priority for these statements.

## Counting the same lattice in two directions

Use the standard [form and ideal correspondence](https://www.math.utoronto.ca/~ila/Cox-Primes_of_the_form_x2%2Bny2.pdf#page=149). A primitive positive integral form up to proper equivalence is an oriented lattice class. Reversing orientation inverts the class. The two orientations give equal theta coefficients. The only proper automorphisms for our discriminants are simultaneous signs. A representation of a norm corresponds to an invertible integral ideal of that norm in the matching class, up to the harmless convention of inverting every class. Thus $A_1(n)=\sum_{d\mid n}\chi_D(d)$ with the quadratic character $\chi_D$. For the classical full-order-series calculation see [Kaneko, On the local factor of the zeta function of quadratic orders](https://www2.math.kyushu-u.ac.jp/~mkaneko/papers/32local_factor.pdf). The parity and information questions here concern its coefficients.

Let a parent have discriminant $\Delta=Dg^2$. For an odd prime $p$, its index-$p$ sublattices are the inverse images of the $p+1$ projective lines modulo $p$. A line contributes a primitive restriction if and only if the form is nonzero on a generator. For $p\nmid gD$, a binary form has two zero lines when split and none when inert. If $p\mid g$ the primitive reduction has rank one with a single zero line. Thus the number of children is

$$
h_p(g)=
\begin{cases}
p-\chi_D(p)&p\nmid g,\\
p&p\mid g.
\end{cases}
$$

Every primitive child has a unique integral parent up to proper equivalence. Choose an oriented basis with leading coefficient $a$ prime to $p$. A shear makes $b$ divisible by $p$, then the discriminant $b^2-4ac=p^2\Delta$ forces $p^2\mid c$. Divide the second basis vector by $p$. Any integral extension of index $p$ must come from the unique zero line of the child modulo $p$. The extension stays primitive. Its automorphisms fix each line, so the above line count really counts proper child classes. This is the same map as extension of proper ideal classes to the overorder. Descend one prime at a time in any fixed order.

For every parent class $i$, let $r_i(n)$ be its half-count and $S_i(n)$ the sum of the half-counts of all its proper children. A vector of norm prime to $p$ selects exactly one retained line. At a norm divisible by $p$, an admitted vector must itself vanish modulo $p$. Every such vector lies on all retained lines. Dividing the vector by $p$ divides its norm by $p^2$. Hence

$$
S_i(n)=\begin{cases}
r_i(n)&p\nmid n,\\
0&p\parallel n,\\
h_p(g)r_i(n/p^2)&p^2\mid n .
\end{cases}
$$

This is the whole-series relation for one descent. No finite interpolation is needed. Iteration proves equality off the conductor for each grouped sum and for every common linear combination.

## What remains when labels disappear

A folded row represents an inverse pair once. Its orbit size $w$ is 1 for a self-inverse class and 2 otherwise. A good split rational prime has two conjugate ideals, occupying one folded row with entry $2/w$. Such primes exist in every folded class by the theorem on primes represented by primitive forms, equivalently by prime ideal distribution in the ring class field. See [Cox on forms and prime representation](https://www.math.utoronto.ca/~ila/Cox-Primes_of_the_form_x2%2Bny2.pdf). A child prime appears only on the parent above which its class lies. Choose one such prime per folded child and erase the prime labels.

Assume first $f>1$. Each column joins one child to one parent. Write
$$
h=\prod_{p^e\parallel f} p^{e-1}(p-\chi_D(p)).
$$
Each oriented parent has $h$ preimages. Since $h\ge4$, each folded parent touches at least two columns. Each child touches one. The stars identify the parent and child rows without an order label. On a parent $i$ the unique sum of child rows reproducing its calibration entries has weight $w_j/w_i$ on child $j$. The ratio is 1 or 2. These are exactly the weights for the proper child classes lying over one orientation of $i$. No single child suffices. Each child row has its own nonzero column, so the parent relations form a basis of all linear dependencies. The weight sum on each star equals $h$. In the one-order control the rows are independent.

There is a further observable that the frozen engine did not exploit. A self-inverse parent admits an improper isometry. On the real plane it is a reflection. Modulo an odd prime its two eigenlines are distinct. They are orthogonal because $2$ is a unit. Both are non-isotropic at an unramified first step. When the reduction has rank one exactly one is non-isotropic. A child is self-inverse exactly when its line is fixed by this reflection, by uniqueness of the parent and the fact that the only proper automorphisms are signs. A non-self-inverse parent has no self-inverse descendants. It follows that a self-inverse parent has $t=2^{\omega(f)}$ self-inverse descendants, where $\omega$ counts distinct prime divisors. The other $h-t$ form pairs. A non-self-inverse folded parent has $h$ folded children, all non-self-inverse.

Consequently for fixed $D$ the entire unlabeled matrix up to permutations is determined by **$(h,\omega(f))$**. Both numbers can be read back, since at least the principal parent is self-inverse. Count its child entries equal to 2 to recover $t$. For $f=1$ the single-order control is one additional pattern, represented by $(1,0)$. This statement refers to the specified one-witness-per-class interface. A large collection with natural sampling frequencies can reveal extra labels.

## Square parity and the infinite series

At any prime $q$ the maximal-order coefficient at $q^{2j}$ is $2j+1$ if split, 1 if inert or ramified. Each is odd. For $p^e\parallel f$ the local square contribution at $v_p(m)=j$ obtained by descent is

$$
C_{p,e}(j)=
\begin{cases}
p^j&j<e,\\
p^{e-1}(p-\chi_D(p))A_1(p^{2(j-e)})&j\ge e .
\end{cases}
$$

Other primes contribute their maximal-order values. This yields claim 2 since $p$ is odd and $p-\chi_D(p)$ is even. The first even coefficient along the square powers of a conductor prime occurs at $p^{2e}$. Equivalently the minimal roots under divisibility at which square parity fails are exactly the full prime powers dividing the conductor.

More generally the parity of the full positive-index theta series has a sparse description. With $r$ running over squarefree divisors of $|D|$,

$$
\sum_{n\ge1} A_f(n)z^n\equiv
\sum_{r\mid \mathrm{rad}(|D|)}
\ \sum_{\substack{m\ge1\\ p^e\nmid m\ \forall p^e\parallel f}}z^{r m^2}\pmod2 .
$$

Indeed an odd exponent at an unramified prime has even maximal-order contribution, and every admitted ramified factor has coefficient 1. At the conductor primes the descent eliminates odd exponents modulo 2. This congruence concerns formal coefficients, not evaluation of a complex number modulo 2.

Weight the oriented classes by a class character of order dividing $2^j$ pulled back from the maximal order. Every weight reduces to 1 modulo a prime above 2, because in characteristic 2 the polynomial $T^{2^j}-1$ equals $(T-1)^{2^j}$. All the preceding parity conclusions pass to the reduced coefficients. For the classical connection between class characters, binary theta series and their $L$-functions see [Kani, The Space of Binary Theta Series](https://www.queensu.ca/academia/kani/sites/acadkaniwww/files/uploaded_files/Papers/theta3.pdf#page=2).

At $D=-39$ the reduced forms have folded representatives $(1,1,10),(2,1,5),(3,3,4)$ with orbit sizes 1, 2, 1. The non-self-inverse pair has order four. A character taking value $i$ on a generator therefore gives weights $1,0,-1$ after folding and pairing conjugates. Lifting this character gives genuine weight-one cuspidal series, with integer coefficients in this case. The new order modifies local factors. It need not produce a new primitive representation. This is an infinite-series argument although the numerical replay reads selected coefficients.

At a ramified odd prime the first multiplier is odd. At an unramified 2 it is odd as well. Both invalidate the claimed threshold outside its stated domain. For a character with odd-order part its weights need not disappear in characteristic 2.

## An anonymous calibration carries sublinear information

Fix $D$ and let $\mathcal P_X$ be all primes from 5 through $X$ not dividing $D$. Write $N=|\mathcal P_X|$. Allow all $2^N$ squarefree conductors from subsets, including the empty one. Conditional on $f$, expose the unlabeled calibration matrix up to permutations, with no metadata. In this model the same result holds under independent uniform random relabelings. Source-specific random seeds and construction costs are excluded. This abstract channel is distinct from reading the files of a deterministic replay.

For squarefree $f$, $h$ is a subproduct of $p-\chi_D(p)$ over these primes. Let $R_X$ contain every distinct prime dividing at least one of those factors. We need the following elementary consequence of the [prime number theorem for fixed arithmetic progressions](https://www.math.tau.ac.il/~rudnick/courses/sieves2015/fixed%20progressions.pdf#page=2).

**Lemma.** $|R_X|=o(N)$.

Fix $0<\delta<1$. At most $(\delta+o(1))N$ primes are at most $\delta X$. For a larger divisor $r$ we must have $p=mr\pm1$ for a positive integer $m\le2/\delta$. Fix $m$ and the sign. For any fixed finite list of odd primes $\ell\nmid m$, large eligible primes $r$ avoid one nonzero residue at each $\ell$, since $mr\pm1$ must also be prime. The relative upper density among primes through $X+1$ is at most
$$
\prod_{\ell}\left(1-\frac{1}{\ell-1}\right)
$$
by applying the theorem to the fixed product modulus. This can be made arbitrarily small by [divergence of the prime reciprocal sum](https://www.math.toronto.edu/ebellah/CMU/21441Fall22/LectureNotes.pdf#page=12). The finitely many multipliers and signs contribute $o(N)$. Take $X$ to infinity first and then $\delta$ to zero. This argument requires no uniform prime number theorem with a growing modulus.

To count subproducts, primes below $\sqrt X$ have at most $O(N\log X)$ choices of exponent each, contributing $\exp(O(\sqrt X\log X))=\exp(o(N))$ possibilities in total. For the remaining $k=o(N)$ primes the sum of exponents is at most $3N$ for large $X$, since the full product is at most $(X+1)^N$. The number of nonnegative vectors is at most
$$
\binom{3N+k}{k}\le \left(\frac{\mathrm e(3N+k)}k\right)^k=\exp(o(N))
$$
with the usual value 1 at $k=0$. Adding $\omega(f)$ costs a factor of at most $N+1$. Thus the total number $B_X$ of possible matrices is $\exp(o(N))$.

At least one matrix leaves $2^N/B_X$ or more conductors possible. Every adaptive binary tree of depth $b$ has at most $2^b$ leaves. Necessarily $b\ge N-\log_2 B_X=N-o(N)$ for worst-case identification. Under a uniform prior the conditional entropy is also $N-o(N)$ bits, since the anonymous record carries at most $\log_2 B_X$ bits. Conversely, one labeled square parity query at each $p^2$ tells whether $p$ belongs to the conductor, proving the matching leading term. The upper bound uses the specified aggregate bit, not access to one arbitrary form row. For non-squarefree conductors the local threshold formula still holds, but the counting statement above deliberately uses only squarefree subsets.

The limit is not a useful estimate at every finite size. [Exact subset counts](capacity.json) for $D=-39$ and $X=97$ give $N=22$, 1,376,256 patterns, largest class 19 and **2.11 bits** of mean residual uncertainty under the uniform prior. These are combinatorial counts by the proven signature, not four million physically assembled archives. [Lean](Boundary.lean) proves the local parity induction from its recurrence, the parity of a product, the binary tree bound and the shortfall implication. The number theory, asymptotics and signature proof are outside the formal kernel.
