# What survives every product of the anonymous primes?

**E5 follow-up · 26 December 2026 UTC · Proof and counterexample**

Research-Gate: diagnostic pure theory with arithmetic checks. No optimization or efficiency claim.

[Initial experiment](REPORT.md) · [Arithmetic assumptions and counting lemma](LAW.md) · [Code](products.py) · [Permutations and checks](products.json)

## The stronger question

In the first experiment the instrument lost the names of the primes. Suppose we give it back multiplication. It can refer to each anonymous symbol consistently, choose any exponents and read **every row** at the resulting product. Could it find the hidden conductor by building sufficiently elaborate combinations?

There is a finite stopping rule for that search. **All single symbols and all pairs, including squares, determine every higher product.** If two entire banks still agree through degree two under one row permutation and one symbol permutation, the same correspondence works at every degree. If there is any discrepancy in this channel, there is one by degree two.

This uses E5's complete coverage. Each distinct symbol stands for one good split rational prime, with exactly one witness per inverse pair of child classes. The product has no visible numerical value, position on the number line, order of acquisition, evaluation time or other labels. The observer knows the exponents it requested. It can multiply only those symbols. A query at the numerical index 25 in the first experiment is a different operation.

## Two indistinguishable orders, and a check that can distinguish others

The entries below use real theta coefficients from direct integer counts. Each comparison uses conductors 5 and 7 in the same field. All four pairs agree at degree one. The middle columns count classes whose cube is the identity, including the identity itself.

| Field discriminant | At conductor 5 | At conductor 7 | What a consistent relabeling can match |
|---|---:|---:|---|
| −47 | 3 | 3 | Every product |
| −83 | 9 | 3 | Single primes only. Squares already disagree |
| −103 | 3 | 3 | Every product |
| −283 | 3 | 3 | Every product |

For $D=-47$, both child groups are abelian of order $5\cdot6=30$. As 30 is squarefree, both are cyclic. Each map to the fixed group of order 5 is an isomorphism on its order-five part and trivial on the other parts. So the two maps are isomorphic over the parent. This proof also applies at $-103$. The direct checks give explicit permutations for all three equal cases, including $-283$. Agreement of the two counts alone would be insufficient evidence.

Why does a square detect the difference at $-83$? For a nonidentity class $g$, the square column returns to the same folded row exactly when $g^2=g^{-1}$, hence $g^3=1$. At the identity the value is 3. Each other returning column has value 1 and accounts for two oriented classes. At conductor 5 four nonidentity folded rows return to themselves. At conductor 7 only one does. This statistic is independent of how rows and symbols were shuffled. It refutes the stronger guess that first-degree incidence always contains everything.

## Why degree two closes the measurement family

Write $H$ for the proper child class group, $G$ for the parent and $\pi:H\to G$ for the natural map. Work in the part of the rational group algebra fixed by inversion. The entry in a folded row is the coefficient **per orientation**. For a symbol with chosen class $g$, its column and its powers are

$$
v_g=[g]+[g^{-1}],\qquad
P_j(g)=\sum_{k=0}^{j}[g^{j-2k}].
$$

Indeed the two conjugate prime ideals split the exponent $j$ between them. Different symbols are distinct rational primes, so their columns multiply by convolution. This uses the usual ideal correspondence [away from the conductor](https://math.mit.edu/classes/18.785/2015fa/LectureNotes7.pdf#page=2) and the [form interpretation in E5](LAW.md). Coincident terms retain their multiplicity. Reversing any chosen orientation makes no difference.

The prime columns form a basis of the inversion-invariant space because each has exactly one nonzero folded position and the list covers each position once. The identity vector $u=[1]$ is observable. Take any column with entry 2 on its child row, which means the class is self-inverse. Its square column is $3u$. At least the principal class supplies one.

For different symbols $i,j$ the pair observation is $v_i v_j$. On the diagonal $v_i^2=P_2(i)+u$. We therefore know every product of basis vectors. Bilinearity determines multiplication everywhere. The group algebra also gives the recurrence

$$
P_0=u,\quad P_1=v_i,\quad P_{j+1}=v_iP_j-P_{j-1}.
$$

This predicts every allowed monomial. The parent at these same norms is the pushforward along $\pi$. It is the unique linear map taking each basis column to its measured parent column. For a paired bank we can recognize a child row from its single incident prime, as in [E5](LAW.md). In a single-order bank one uses its own columns directly. Thus a single consistent relabeling through degree two intertwines all further observations, even adaptive ones. This proof does not require recovering the oriented class group from the table.

## Even the full abstract class group leaves a large uncertainty

The following bound uses an even stronger observer. Give it the whole abstract abelian group $H$ and the map to the fixed parent $G$, up to isomorphism over $G$. This includes the class multiplication table. No chosen generators, numerical labels or distinguished prime symbols beyond one per inverse pair are attached. The map determines the product observations by the preceding construction.

Fix $D$ as in E5. Allow any squarefree subset of the $N$ admissible primes up to $X$. **The number of possible group-and-map records is $\exp(o(N))$.** Thus even this observer still needs $N-o(N)$ further yes/no answers in the worst case to identify the conductor. Under the uniform prior it retains $N-o(N)$ bits of uncertainty. The original $N$ labeled parity questions still suffice. This statement concerns a growing prime pool. It does not imply near-total ambiguity at any specific small cutoff.

Here is the count. The [E5 lemma](LAW.md) gives $\exp(o(N))$ choices of the order $n=|G|h$ and $o(N)$ possible large prime divisors. For a fixed $n$, write $a_r=v_r(n)$. By [finite abelian decomposition](https://kconrad.math.uconn.edu/blurbs/grouptheory/finite-abelian.pdf), the number of group types is the product over $r$ of partition numbers $p(a_r)$. The elementary bound $\log p(a)=O(\sqrt a)$ follows by expanding the partition generating function. For $t>0$,

$$
\log p(a) \le at+\sum_{k\ge1}\frac{1}{k(e^{kt}-1)}
\le at+t^{-1}\sum_{k\ge1}k^{-2}.
$$

Choose $t=a^{-1/2}$ for positive $a$. The small primes $r\le\sqrt X$ have total exponent $O(N\log X)$, giving $\sum\sqrt{a_r}=O(\sqrt{\sqrt X\,N\log X})=o(N)$ by Cauchy–Schwarz. The large primes have total exponent $O(N)$ and occupy only $o(N)$ places, giving $o(N)$ again. This bound is uniform over the eligible orders.

For a fixed domain group count maps to $G$ up to domain automorphisms. Only primes dividing $|G|$ can contribute. Within a block of cyclic factors of identical order, retain one generator for each distinct nonzero image. Subtract it from every duplicate with the same image. These invertible changes and permutations leave at most a constant depending on $G$ possible image lists per block, regardless of multiplicity. For each of the finitely many relevant primes there are $O(\sqrt{N\log X})$ distinct cyclic exponents, since their sum is at most $O(N\log X)$. This contributes another factor $\exp(o(N))$. Counting all homomorphisms up to these changes is already enough for an upper bound on surjections up to isomorphism. The binary-tree and entropy arguments now follow exactly as in E5.

## What was checked

From the Lab root run

```bash
here=CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor
python3 -B "$here/products.py" --check
PYTHONPATH="$PWD" python3 -B "$here/closure.py" --check
```

This proof check is separate from the frozen forecasts. The $-47$ collision and $-83$ square counts were inspected during development. The $-103$ and $-283$ pairs were additional arithmetic checks outside the E5 panel. These were selected examples, without a statistical sampling claim. Two Sol reviews independently checked the group counting argument and the ideal-product interpretation. [FormalGen](closure.json) checked two [Lean theorems](Closure.lean) and rejected a change from all pairs to squares alone. There is no historical priority claim.

The formal argument assumes a complete finite diagonal basis with nonzero weights, one common self-inverse symbol, and the recurrence obtained by prepending a symbol to a word. If the symbol is already present, subtract the column obtained by erasing one occurrence from the old word. The first lemma recovers the scaled multiplication operators from pair columns. The second proves equality on **every finite word**, using agreement of the pairs and nonzero diagonal weights. The proof that ideal columns satisfy these assumptions, the passage to parent rows and the asymptotic bound are outside Lean. Rejecting the changed statement checks the integrity of the proof request, without deciding whether that weaker hypothesis would sometimes suffice.

* Eight banks used 104 prime and 764 degree-two columns, or 1,696 and 12,976 folded row entries respectively. A direct comparison searched for one common permutation using color refinement and branching. Every positive correspondence was checked entry by entry.
* The constructor received the prime and pair arrays, then predicted all 4,144 degree-three columns. The grader directly counted the 20 cubic products with repetition from each bank's four smallest witnesses. **160/160 columns, 2,480 entries matched.** The other 3,984 were predictions only. The choice of small numerical primes was confined to grading.
* An initial implementation placed the repeated symbol incorrectly for $p q^2$. A direct count at $-47$ caught it. After the fix, deliberately omitting the recurrence subtraction failed on all 128 tested products containing a repeat and on none of the 32 with three different symbols.
* A generic graph comparison exceeded its 60-second limit. Joint refinement of rows and symbols replaced it. One complete replay took 0.74 seconds wall, 0.52 user CPU, 0.01 system CPU and 15,484 KiB peak resident memory. These are diagnostic costs on this host.

**Implication for the Engine.** An observer should check whether the next proposed measurement is already a function of its transcript. Here it can exhibit the recurrence before requesting even one cubic. An independent cubic is useful for challenging the arithmetic assumptions or detecting an instrument error. Within those assumptions it buys zero new distinctions. The next useful intervention must reveal something outside the closed family, such as the link between a numerical norm and a prime symbol.
