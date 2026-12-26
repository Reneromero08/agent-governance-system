# Ten values agree, then the reader changes where it looks

**Knowability Engine E11 · 26 December 2026 UTC**

Research-Gate: diagnostic theory, a frozen finite challenge and a post-run deduction. No optimization or promotion.

[Protocol](PLAN.md) · [Mathematical argument](LAW.md) · [Weights and exclusions](cases.json) · [Independent inversion](audit.json) · [Transcripts](challenge.json) · [Lean receipt](kernel.json) · [Replay](replay.sh)

**One field can sound exactly like two, even when we measure on both sides of the critical line.** A first answer can tell us where to measure next. The useful information is the scale at which the reflection law has to hold.

![Four successful matches across six fixed menus. The adaptive pair places the two-field signal 0.038584 away from the required integer.](adaptive.png)

## The concrete example

Take a positive weighted sum of nine ideal-class L-functions from the field with discriminant −179,143. Compare it with another sum of nine, five from −179,119 and four from −179,167. The two foreign fields each supply half the total weight. A coefficient is an ordinary Dirichlet coefficient of the sum. Every site uses the same weights.

The following ten complex-plane sites agree **exactly**, along with the coefficient at 2.

| What was measured | Sites |
|---|---|
| Two real reflection pairs | 3.5, −2.5, 6.5, −5.5 |
| Center and positive critical heights | 0.5, 0.5 + 1.25i, 0.5 + 2.5i |
| A nonreal reflection pair | 0.75 + 2i, 0.25 − 2i |
| A regular value of each nontrivial series | 1 |

The agreement means a strictly positive solution to the **exact** equations exists. Its weights are specified by a square linear system. The printed decimals are approximations to that solution. The smallest physical weight exceeds 0.0179. The independent rational enclosure puts its maximum absolute weight error below $3.09\times10^{-21}$. A solver returning a tiny residual alone would not establish this.

### How the reader separates them

The reader can reuse the value at −2.5 as a pilot. We charged it again to make the intervention standalone. Apply a known gamma correction to obtain $W_3$. If one field explained this reading, its discriminant magnitude would be at most 288,816. That bound chooses index $m=\lceil\log_2(288816)\rceil+6=25$.

Now take the pair at **25.5 and −24.5**. With $R_m=F(1/2+m)$ and $W_m$ defined in [§3](LAW.md), a single field must satisfy
$$ (W_m/R_m)^{1/m}=d\quad\text{for an integer }d.$$
The inside mixture gives 179,143. The other gives approximately **179,143.038584**. Its error interval contains no integer. This settles the two-field case after three values total, or two new values if we reuse the pilot. For the one-field example the reader continues to index 26. At finite precision it reports unresolved and bounds possible contamination. An integer by itself never proves that one field generated the signal.

## Every planned outcome

Commit `6595b7f37` froze the panels, observer and stopping rules before acquiring measurements. We used the first and last of 41 structurally eligible triples, with no replacements. Six fields supplied 455 folded nontrivial character modes. The three menus in each row were solved separately.

| Middle magnitude | Available modes | Four real values | Eight values | Ten values and coefficient 2 |
|---:|---:|---|---|---|
| 48,823 | 150 | 7 positive weights | Excluded | Excluded |
| 179,143 | 305 | 7 positive weights | 14 positive weights | 18 positive weights |

The exclusions have integer separating functionals tested on every mode. They exclude the prescribed equal-mass outside construction using these two neighboring fields. They say nothing about different donor fields, mass ratios or amplitudes in a larger family. These are deliberately constructed collisions. Their fraction is not an estimate of prevalence.

| Reader | Extra knowledge | Sites used per two-field case | Sites used per one-field case | Largest index used anywhere | Maximum raw $\log_2$ magnitude, rounded up |
|---|---|---:|---:|---:|---:|
| E9 adaptive four | None | 4 | 4 | 1,074,858 | 53,027,037 |
| Adaptive five | None | 3 | 5 | 26 | 487 |
| Fixed schedule with early stopping | Common-field bound 180,000 | 2 | 4 | 25 | 465 |

All three rejected all four substitutions. None rejected the four single-field inputs. Each of the twelve tiny-contamination controls, at weight $2^{-384}$ from the lower donor, gave exactly the same integer answers as its one-field counterpart. The raw magnitudes above are exponents of values, **not** required mantissa bits. The largest absolute binary logs after gamma correction were below 18,757,288, 454 and 437 respectively. The recorded binary logs use 40 fractional bits with at most one unit of error, including rounding. Query count, dynamic range and computational cost are different resources.

**The simpler controls won the pairwise comparison.** Coefficient 5 alone separated all four pairs. So did the held-out critical value at height 3.75. For the ten-value match the coefficient was 0 versus approximately 0.026563. The largest quadrature difference at 3.75 was 0.254523. These tests compare the two supplied explanations directly. They do not exclude every other possible one-field explanation of an anonymous measurement.

The large-index reader has a compensating advantage. On the extended one-field example its upper bound for foreign mass was below $3.33\times10^{-7}$, compared with 0.00549 for the five-reading schedule. Smaller reach can cost sensitivity. These are conservative bounds from this particular score and error model.

## The general question

The [derivation](LAW.md) gives three separate statements for normalized finite positive mixtures of nonreal class characters with unbounded imaginary quadratic discriminants. The question is whether all contributing modes occupy one field.

| Allowed observations | What the argument gives |
|---|---|
| Any preassigned finite complex sites, plus any finite coefficient set | Exact collision between a one-field and a disjoint two-field explanation |
| Any deterministic, uniformly bounded adaptive sequence with $\Re s\ge 1/2$ and coefficients | A single reply rule that both types of explanation realize on every finite path |
| Adaptive real values on both sides, exact arithmetic | Four suffice, or five with logarithmic reach in the inferred scale |

The second statement was derived **after** the experiment. It explains the joint role of two kinds of access. Asking an informed next question helps only if the permitted measurements expose the missing scale. One can even fool measurements on the whole ordinary convergence half-plane $\Re s\ge1+\epsilon$ within any fixed uniform absolute error. See [§4](LAW.md) for the quantifiers. These results concern a family of sums. They do not assert ambiguity of an individual eigenform against every other eigenform or a theorem for the entire Primon model.

## What was checked

* [Source](acquire.py). Enumerate reduced classes and verify that the split prime 2 traverses the folded cycle in both directions. A Fourier–Bessel expansion and a split Mellin integral with independent lattice counts agree across the grid. The largest upper bound on their absolute difference in the stored normalization was below $1.56\times10^{-40}$. Both share the same class labels and classical reflection mathematics. We stored dyadic enclosures of radius $2^{-106}$.
* [Fit](solve.py). The linear program proposes a support using only permitted columns. The normalization rows give each field unit mass before applying the exterior factors of one half. Subtract constant or already constrained rows, rescale and precondition the square solves. Ball arithmetic verifies invertibility and strict positivity. For an exclusion, the saved functional is nonnegative on the columns and negative on the requested vector. No proposal uses the reserved probes.
* [Audit](audit.py). Rebuild the constraints directly using their own site coordinates and the actual field masses 1, 1/2, 1/2. Round the matrix scaled by $2^{94}$ with each entry rigorously within 2. Invert the rounded integer matrix C over the rationals. With dimension n, $\rho=2n\|C^{-1}\|_\infty<1$ bounds the relative perturbation. The approximate solution x changes by at most $\rho\|x\|_\infty/(1-\rho)$. All four minimum weights exceed 0.0085 and the largest error is below $3.69\times 10^{-20}$. This uses a second coordinate construction on the same source intervals. Removing both reserved columns at source reproduced all six proposals and certificates.
* **CatOS** reconstructed odd principal coefficients through 15 via the rectangular Epstein log derivative. At odd norms the principal form $x^2+xy+(d+1)y^2/4$ has even y since $d\equiv7\bmod8$, yielding the rectangle by completing the square. Orthogonality checks that the sum over all folded modes counted twice plus the trivial ideal count equals h times this principal count. We checked all 48 field–norm combinations including the reserve at 5. This tests normalization and a trace, with limited variation because these principal coefficients are just square indicators at such small norms.
* [Observer](observer.py) and [source adapter](challenge.py). The decision routine gets integers from an anonymous value callback. Only the bounded comparator receives a size ceiling. At the pilot both evaluations of the released values have been cross-checked. At distant points the source uses known field scales and tail bounds. This is a simulated continuation oracle on actual analytic series. It has **no demonstrated physical implementation from a finite gas record**.
* [FormalGen](certify.py) accepted eight [Lean statements](Adaptive.lean) and rejected a changed hypothesis. The math of the limiting construction, the special functions and the whole software implementation remain outside the formal certificate. Sol reviewed independent parts of the proof including the need for simultaneous attainable neighborhoods, a common discriminant for the product construction and the uniform-budget qualifier. External replication, priority and full analytic verification remain open.

### Enclosures and debugging record

For the Fourier expansion in [§1](LAW.md), $\Re(s-1/2)\le6$ at the real and off-line sites and the divisor sum has modulus at most $k^7$. Once the Bessel argument $x=2\pi Hk$ exceeds 135, the integral bound in §1 and $H\ge\sqrt3/2$ give a remaining inner sum bounded by $4k^7e^{-x}$. At 1 the Laurent term common to all classes cancels and the class-dependent logarithm is $\pi\log A/\sqrt d$. Critical readings use the [earlier real expansion](../line/spatial.py). For heat cutoff N with $\alpha N\ge111,\ \alpha=2\pi/\sqrt d$, the remaining completed sum per class is bounded by $4e^{-\alpha(N+1)}/[\alpha(1-e^{-\alpha})]$ by integrating both tails and bounding the class count at k by k.

For the distant pairs the right series uses norms through 16 and error at most $16^{2-j}/(j-2)$. On the left, in right units, the split integral at $s=1/2+j$ replaces each term by itself times
$$K=\frac{\Gamma(s,x)+x^{2s-1}\Gamma(1-s,x)}{\Gamma(s)},\qquad x=2\pi k/\sqrt d.$$
Integrating the lower tail and bounding the second term gives $|K-1|\le x^s(1/s+1/(s-1))/\Gamma(s)$. On the split integration range $t\ge1$, $t^{-s}\le t^{s-1}$. Thus $0\le K\le2$ and twice the right tail bound suffices. The source converts to $W_j$ using $d^j$. Recover the raw left log for pricing by adding $2\log_2\Gamma(s)-\log_2\pi-j\log_2(4\pi^2)$ to $\log_2 W_j$.

During verification an early assertion required one interval enclosure to be nested inside the other. Two independent enclosures must intersect. We checked intersection, retained both positivity tests and preconditioned the interval solve to meet the original residual check. An import also changed numerical precision in the first masked replay. Isolating the audit from the reader restored byte-identical proposals at the intended precision. No menu, policy, tolerance, field or answer was changed.

## What the Engine should retain

The graph led to [active reads](../../knowability_reports/active_reads.md) and [peer projection](../../peer_projection/README.md). The transferable decision is to ask which rival changes the answer to the actual task. A measurement that eliminates one stored rival may leave a different one with the same consequence. Here the integer scale and the sign of the two-defect score test all positive mixtures under the assumptions. The difference between scale discovery and testing a supplied scale matters more than adding more fixed sites.

The investigator supplied the representation, theorem and policies. The software proposed rival supports, verified them and chose the next indices from answers. No trained weight improvement or autonomous discovery of the analytic theorem is claimed. The next useful test should price a real source of left-side information, or demonstrate an obstruction to extracting it from the allowed observations. Repeating a larger grid alone cannot settle that question.

Run `bash replay.sh` in this directory. The Lab Python 3.14, python-flint 0.9, SciPy, NumPy, CatOS, FormalGen with Lean 4.37.1 and system Python with Matplotlib are used. The replay supports `MIRROR_PYTHON` and the existing disk-cached flint wheel. One full low-priority replay took about 153 seconds here. This is a reproducibility record, with no speed comparison.
