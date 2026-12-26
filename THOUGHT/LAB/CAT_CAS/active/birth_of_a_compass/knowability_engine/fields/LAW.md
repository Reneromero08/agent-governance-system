# What a last measurement must do

Research-Gate: diagnostic mathematics. [E18 report](REPORT.md) · [Frozen protocol](PLAN.md) · [Table](waves.json) · [Seven-field sampler](../universal/LAW.md)

## First distinguish two possible meanings of 27

The Compass can request 27 responses. The instrument designer decides how many sites will be available. These resources have different lower bounds. This study fixes $A_{jk}=L_k(5/4+4ji)$ for $j=1,\ldots,29$, writing $i$ in the argument for the imaginary unit. The 89 series are the distinct nonreal ideal class characters up to inversion in seven specified imaginary quadratic fields. Coefficients are normalized nonnegative real weights with at most three fields active. A mixture need not have an Euler product.

* Every 26-subset of these 29 **fails** on the frozen disk model by a common transcript. Even 29 perfect readings **fail** by an interior intersection.
* With **the same first 26 values**, allowing an arbitrary final real height and exact observations gives a mathematical route to 27. This uses a different access assumption. No such additional height was measured in E18.

## The exact obstruction

Let $P$ contain the 54 modes of fields −1031, −1151 and −1223, and $Q$ contain the 31 modes of −1039, −1063 and −1103. Realify the measurements to 58 rows. The set of possible replies on each support is the convex hull of its columns. Form
$$M=\begin{bmatrix}\mathbf1^T&0\\0&\mathbf1^T\\A_P&-A_Q\end{bmatrix},\qquad
b=(1,1,0,\ldots,0)^T.$$
A positive solution of $Mw=b$ means that two mixtures with disjoint supports have **the same entire reply**. Any adaptive strategy, on any sequence from this table, follows the same path on both. This conclusion is unaffected by repeating sites or choosing a private random seed if a sure guarantee is required. Under a uniform prior on the two indistinguishable inputs even a randomized method can succeed on at most half on average for the specified tolerance.

The [search](obstruction.py) maximized a common lower bound on all weights for one pair at a time. Its first pair gave a witness. Only the [integer certificate](exact.json) and [independent checks](rank.py) support the conclusion. Write $M_0$ for the matrix of stored centers, $w$ for the recorded rational weights, and $C$ for the approximate right inverse. Use max norm on vectors and maximum absolute row sum on matrices. Set
$$p=\min w_i,\quad c=\|C\|_\infty,\quad d=\|I-M_0C\|_\infty,\quad r=\|M_0w-b\|_\infty.$$
Perturb any real response coordinate by at most $\eta$ and leave the two mass rows intact. Calling the perturbation $E$, we have $\|Ew\|_\infty\le 2\eta$ by positivity and normalization and $\|EC\|_\infty\le 85\eta c$. For $D=1-d-85\eta c>0$ the Neumann series gives a right inverse $C((M_0+E)C)^{-1}$ of norm at most $c/D$. Apply it to the residual to correct the weights. The correction has norm at most
$$c(r+2\eta)/D.$$
Whenever this is below $p$, both mixtures stay strictly positive, each mass remains one and equality is exact. The response table has actual error below $2^{-68}$ per coordinate. The recorded constants give

| Quantity | Checked bound |
| --- | ---: |
| Smallest stored weight | > 0.00847467 |
| Inverse norm $c$ | < 33.596 |
| Defect $d$ | < $4.464\cdot10^{-11}$ |
| Change per weight at $2^{-68}$ | < $7.14\cdot10^{-14}$ |
| Open radius preserving a positive solution | > $9.27\cdot10^{-5}$ |

The open radius uses $(p(1-d)-cr)/(c(2+85p))$. The mixtures may vary with the perturbation. It is a stability result about the **existence** of a collision, not an observational noise floor. The two displayed lists of rational weights are valid with noisy replies. Nearby real weights work for exact replies. Reproducing exact binary equality between the two rounded witness vectors is unnecessary and is not claimed.

### Why the dimension is really 25

The corrected matrix has full row rank 60. Its positive solution set contains a relatively open subset of dimension $85-60=25$. This alone need not count distinct replies. Separately, [rank.py](rank.py) verifies full column ranks 54 and 31 of each side with a normalization row. Each uses a rounded left inverse $L$ with $\|I-LA\|_\infty+\|L\|_\infty n\,2^{-68}<1$ for its $n$ columns. Thus every exact common reply determines both weights uniquely **given their respective supports**. Mapping the affine solution set to common replies is injective. The intersection of the two response hulls has dimension
$$\boxed{(54-1)+(31-1)-58=25}.$$
This is a family of common records. Within this particular pair of supports each record has exactly one explanation per support. The 25 counts different records, not a 25-dimensional set of explanations at one record. The individual ranks also persist inside the stated open radius.

More generally the possible differences lie in $A(\Delta_P-\Delta_Q)$. Relative interior overlap and surjectivity of the normalized difference map imply stable ambiguity. If the two compact hulls are disjoint a separating affine functional exists. To recover a particular field sum it suffices that the remaining differences be harmless for that sum. For disjoint triples they cannot all be harmless. Merely counting columns or showing a signed null vector leaves positivity unresolved.

## Why 27 can still make sense

The [prefix rank check](prefix_rank.py) was added after the outcome to distinguish a weak first block from a weak menu. It uses only the original centers and errors. At the actual 26 heights there are 53 equations with normalization. On 34 triples there are at most 48 modes each and the equations have full column rank. For the remaining 54-mode triple, adjoining the indicator of −1031 gives an invertible square system. All 35 residual tests give defect including table error below $2.85\cdot10^{-11}$.

Thus for **exact** prefix values every triple contributes at most one point except the largest, which can contribute a segment. Taking an interior point of the largest simplex and moving slightly along the one remaining direction changes the −1031 share. These particular 26 values alone can never suffice uniformly.

### An unrestricted final height

Fix any exact admissible prefix. For two distinct points their difference is a nonzero real weight vector $v$. The last reply must avoid $\sum v_i L_i(5/4+it)=0$. On the segment the same test applies to its direction $v$. For a point outside its affine line, let $u$ be the displacement from a point of the line. It suffices to require
$$\operatorname{Im}\left[\left(\sum_i u_i L_i(5/4+it)\right)
\overline{\left(\sum_i v_i L_i(5/4+it)\right)}\right]\ne0.$$
This tests whether two independent directions project onto a common real line. A point already on the affine line is covered by the direction test. Duplicate explanations are merged.

Each forbidden equality is a nonzero polynomial in the real and imaginary coordinates of a prospective row. The last one is nonzero because $u,v$ are linearly independent, so real and imaginary row components can be assigned to separate them. The [E17 prime-phase argument, §1](../universal/LAW.md) shows that the closure of the continuously varying one-row image contains an open set. Therefore none of these nonzero polynomials vanishes identically on that curve. Each restricts to a real analytic function with isolated zeros. For a given exact prefix, **all but finitely many heights in a compact interval of positive length separate the surviving candidates**. The exceptional list changes with the reply. This gives an exact query-tree argument, without an effective noise margin or a finite cost for selecting and calibrating the height.

### A finite supply of potential continuations

One can also give a conservative existence bound for how many sites to offer. Let $K$ be the countable field generated by rational numbers and all first-block entries. By the E17 argument with polynomials over $K$, take 48 further sites on a common generic new step whose real coordinates are jointly algebraically independent over $K$. They can be confined to a finite height range by restricting the new positive step to a small interval. Exclude repetitions of the prefix. These are hypothetical extra choices.

If ambiguity involves only the largest triple, its line direction is defined over $K$ and every such fresh row sees it. Otherwise a compatible point from another triple shows that the prefix reply $y$ has transcendence degree at most $48-1=47$ over $K$. All candidate points and an affine parametrization of the line are defined over $K(y)$ by elimination. Each useless continuation imposes at least one nonzero polynomial equation over that field in its own row variables. If there were 48 bad rows they would lose at least 48 degrees of freedom, while adjoining the prefix added at most 47. This contradicts the independence of the rows over $K$.

Consequently 26 actual prefix measurements plus one adaptively chosen reading among 48 generic additional sites would suffice in the exact model. The count of 74 offered is only an upper bound. For a wholly generic progression the lower bound against **arbitrary** 26-step adaptive strategies follows from full rank after adjoining a field total on the largest support, at each 26-subset, using the centroid path. These exact claims depend on the E17 analytic argument and await external review. They do not make the frozen 29-site experiment pass.

## Finite precision

For a reported coordinate vector $y$ and component errors $e$, every weight vector on a proposed support satisfies, for any real filter $q$ and field indicator $h$,
$$h^Tx\le q^Ty+|q|^Te+\max_i(h_i-(A^Tq)_i).$$
Apply it also to $-h$. Replacing $h$ by zero gives a support rejection test. Quantize $q$ first and check the inequality with integers. The [reader](reader.py) uses outward rounding to units $2^{-48}$. Bounds are conservative because the independent component boxes contain the legal complex disks. The same argument with two simplexes replaces the final maximum by a sum of two maxima and gives an upper bound on the remaining field gap for a common hypothetical next reply. Floating solves suggest filters and never certify support exclusion themselves.

The posterior coordinate midpoint has error less than $1/8192$ if the diameter is below $1/4096$. A refusal can mean a real ambiguity or slack in a bound. The latter does not imply any impossibility. The full-menu collision bypasses this distinction entirely.

## A useful fixed comparison beyond this menu

There is also a simple sufficient budget for a wholly generic fixed grid. Two admissible supports together use at most six fields. The smallest field has four modes, so the largest union has $89-4=85$ columns. With 42 complex rows plus normalization, the E17 independence argument gives full column rank on every such union. Thus 42 generic fixed readings suffice for exact weights in this group model. This is an upper bound. It gives neither a minimum nor a guarantee on the tested step or with noise.

The same count puts the 25 in perspective. On the six fields above the disjoint simplex dimensions sum to 83. With $m$ complex sites and full joint rank, a strictly interior intersection has $83-2m$ dimensions in weight-pair space. When both individual maps are injective this also counts common record dimensions. At 29 sites the answer is 25. Losing two dimensions per new independent complex site describes a rank count only while an interior solution survives. A single targeted observation could destroy positivity immediately. **The evidence for 25 here includes a strictly positive witness.** Dimension counting on its own cannot supply one.
