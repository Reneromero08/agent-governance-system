# E17 · A first reply can rule out the wrong next experiment

Research-Gate: diagnostic finite certificates and a mathematical transfer. No local optimization or deployment.

[Plan](PLAN.md) · [Analytic proof and limits](LAW.md) · [Reader](reader.py) · [Rivals and rule](policy.json) · [Independent arithmetic](audit.json) · [Score](grade.json) · [Formal scope](Switch.lean) · [Replay](replay.sh)

**On this seven-wave menu the price is exactly two complex measurements with feedback, three without.** The same result holds for a return amplitude on a 17-vertex cycle. The unknown signal is an arbitrary nonnegative normalized mixture with at most three active modes. Every coordinate must be recovered to strictly below $1/8192$ (122.0703125 ppm). A measurement at a listed site may suffer any complex error up to $2^{-32}\max(1,|F|)$. The observer knows its dictionary. No physical apparatus was measured.

![The first-reply plane and an explicit pair of competing waves](switch.png)

## A rival with no shared field

The rows below give weights in percent rounded for display. [Exact weights](policy.json) are in gas → pairs → 12 → boxes → first delta, split by sign. The two total masses are one.

| Mixture | −1031 | −1039 | −1063 | −1087 | −1103 | −1151 | −1223 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 30.17844 | 43.15518 | 0 | 0 | 0 | 0 | 26.66638 |
| B | 0 | 0 | 43.87326 | 40.07143 | 0 | 16.05531 | 0 |

At $\Re s=5/4$, both allow the same replies $0.9031644-0.8754781i$ at height 20 and $0.5387992-0.1124904i$ at 40 (display rounded). At 60, A gives about $0.6336070+0.2730091i$ and B gives $0.6315498+0.2527880i$. The reader recognizes the first reply as one where asking at 40 could be useless. It requests 60. Keeping 60 as a fixed second choice fails on seven other rival pairs. A different adversary defeats 40 and 60 together.

## What the Compass learned from the arithmetic

The observer receives three calibrated complex rows, with no mixture labels. It derives all the rival weights and switch regions by solving linear equations. The hypothesis of three active modes, menu, error model, branch template and acceptable price are supplied. The reader spends a single bit of feedback on the address of its next measurement. The first value is retained at full precision for reconstruction.

| Public table | Rivals at 20+40 / 20+60 / 40+60 | Minimum opposite-box gap | Two adaptive, max error bound | Three fixed, max error bound |
| --- | ---: | ---: | ---: | ---: |
| Class characters | 3 / 7 / 3 | >0.01084386 | <1.025 ppm | <0.123 ppm |
| Cycle | 7 / 5 / 5 | >0.00018334 | <11.954 ppm | <2.497 ppm |

Bounds are coordinate diameters of the compatible mixture set, rounded upward. They hold for **all** allowed mixtures and errors on these tables. The fixed triple has tighter certified precision. Each fixed pair admits disjoint triples differing by at least 1/3 in a share. Each singleton occurs in such a pair, so one reading cannot suffice. Two readings fixed in advance fail, including a strategy that merely decides whether to stop after the first. Neither result rules out other instruments or task-specific priors.

## Why the intervals cover every possible failure

Let $A$ stack the six calibrated real rows, each component accurate to $1/S$ for $S=2^{68}$. For complex site $j$ with coordinate rows $a,b$, use
$$e_j=1/S+2^{-32}\max(1,\max_i(|a_i|+|b_i|+2/S)).$$
Both components of a legal reply lie in these bounds about the calibrated mixture. Positivity and total mass one justify using the largest column. The decoder allows the slightly larger coordinate boxes throughout.

* **Small union.** For two candidate supports using at most five atoms together, extend their union to five columns. The system with normalization and the four measured rows is square. Multiply the absolute inverse by the error vector $(0,2e_1,2e_1,2e_j,2e_j)$ for the chosen continuation. This bounds every coordinate of the difference. Take the worst over 21 such unions. For the three-site baseline pad to six and choose the tightest nonsingular six-row bound including normalization for each union.
* **Disjoint triples.** Six atoms in a union implies no overlap. For each of seven six-subsets and ten unordered splits, order the sides with the first atom on the positive side $P$. Append its indicator to the system above and set the sixth right-hand side to one. The signed difference $z=x-y$ has sum zero and $\sum_{i\in P}z_i=1$. The center solves this system with the other five right-hand sides zero. The absolute inverse times the same errors with one final zero yields component radii $u_i$. Reject only if a sign is impossible across that interval. All survivors here have strict correct signs at their centers.
* **Route.** Any common first reply has to be inside the box obtained by projecting the positive part of this center onto both first rows $a$. For each coordinate the radius is $e_1+\sum_{i\in P}|a_i|u_i$. The two sets of forbidden boxes are disjoint, measured by the minimum over cross pairs of the largest coordinate clearance after both radii. Ask at 40 unless inside a 20+40 box. Inside one ask at 60. No six-atom ambiguity survives the chosen continuation. The smaller unions have the bounds above.
* **Decode.** Enumerate the 35 closed triangles. Intersect the three simplex inequalities with the bands of all acquired components. A nonempty bounded polygon, segment or point has a vertex. Return the first feasible boundary intersection. Every allowed signal is itself feasible, so the diameter bound applies to the output. [An independent cofactor computation](audit.py) rederives all 630 systems over the two domains without calling the elimination routine.
* **Force the failure.** The center rivals agree exactly at the calibrated matching rows. The challenge rounds to $2^{-48}$ per coordinate. Rounding plus column uncertainty lies strictly within the smallest legal disk for each true wave. This certifies overlapping physical reply sets. It does not imply exact equality of the underlying unrounded analytic values.

## Calibration and costs

Across discriminants $-d$ the class orders are 35, 23, 19, 9, 23, 41, 35 respectively. The folded norm-two cycle covers every inverse pair. For the first character, with $C_g$ denoting a partial class zeta, the calibrated signal is
$$\sum_{m=1}^{(h-1)/2}-2\cos(2\pi m/h)(C_1-C_{g^m}).$$
The coefficients sum to one by the root-of-unity identity and reproduce the full series. Each field is one public atom. At three sites the 21 complex entries require 1,804 Bessel evaluations using [E16 calibration](../menu/calibrate.py). The separate split-theta check uses 7,655 incomplete-gamma pairs. CatOS checks 448 principal coefficients. These checks share the class labels and character convention. For the walk the atoms are $\exp[-it(2-2\cos(2\pi m/17))]$, $1\le m\le7$. Three spatial matrix exponentials independently check 21 values. Mode eight and the constant mode are excluded. This is a mathematical transfer with the identical inference code.

Per domain the plan costs 315 small matrix inversions plus 315 cofactor checks for audit. A reader then tests at most three gas boxes or seven cycle boxes per input. It can inspect up to 35 triangles and $35\binom{11}2=1925$ candidate intersections for two readings, versus $35\binom{15}2=3675$ for three. Counting public data as well, $n$ unknown packets use $21+2n$ complex values versus $21+3n$ with the same table. These are sample counts. Actual calibration effort, exact arithmetic, sequential latency and storage remain separate.

| Challenge | Height 40 / 60 chosen after 20 | Largest observed adaptive error | Adaptive / fixed intersections tested |
| --- | ---: | ---: | ---: |
| Gas, 68/68 within target | 62 / 6 | 0.01484 ppm or less | 59,027 / 112,484 |
| Cycle, 76/76 within target | 62 / 14 | 1.02681 ppm or less | 66,659 / 126,519 |

Both baselines passed all cases with three readings. Always taking sites 1 and 2 would collapse six gas cases into three common transcripts and fourteen cycle cases into seven. The adaptive reader queried a different second site on every one of those inputs. It compared the first reading to 198 boxes in total on gas and 490 on the cycle.

The [challenge](challenge.py) comprises seven pure signals, 35 uniform triples and both sides of each rival. It constructs legal replies from independently checked enclosures. It reuses public columns and deliberately tests the compiled policy's weaknesses. It is a deterministic certificate exercise, not a blind field survey or independent population estimate. The unknown-signal callback exposes only the requested two entries. A separate baseline reads all three. Labels enter grading after answer serialization.

## What is established at which level

* [Analysis](LAW.md) gives a generic-step argument for all nonreal unramified class characters modulo inverse in imaginary quadratic fields. The key invariant is the number of independent constraints one still has to spend after the common first transcript. The lower bound uses nonplanarity of a simplex slice. The upper bound uses prime phases and an algebraic independence argument. Separate Sol reviewers examined the three arguments. This is a proposed mathematical result awaiting independent external review, with no priority claim.
* [FormalGen](kernel.json) checks seven Lean statements covering conditional safe switching, the converse obstruction, a fixed-policy witness, two counting implications and two interval inequalities. A changed statement is rejected by the lock. The analytic argument, class field facts, graph argument, numerical enclosures and table-specific computations are outside those seven statements.
* The graph's [quadrature example](../../../../../_refactor/handoffs/PRIMONSWARM-20261222125408.md) motivates counting both real coordinates. [KBQA's observation](../../../../../_refactor/handoffs/KBQA-20261226064612.md) concerns a separate coefficient service. This experiment uses direct complex values and leaves that lane's stop intact. No weight update or claim of a universal autonomous learner follows.
* **Paused frontier.** At fixed real part above one, noise rules out uniformly identifying an unbounded catalogue in boundedly many readings, even with arbitrary adaptive heights. The finite experiment does not resolve which stable distinctions survive toward the critical strip or outside a known catalogue.

## Replay

Run `bash replay.sh` from this directory with the Lab Python, python-flint 0.9, Lean and matplotlib. Override `SWITCH_PYTHON` for a different installation. The script compares existing receipts and image bytes. All runs are single-worker. The plan and operator source were fingerprinted in the session before calibration (plan SHA-256 `3edc34ce992647f725372c5bda8b3472827dc468d1beed73cab2598c91cb83ef`). Shared Git index contention delayed the local commit until after calibration. Commit `681ca74ae` fixed the table, policy and reader before challenge generation.
