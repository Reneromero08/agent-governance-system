# E18 · Can 27 readings recover three fields across all 89 modes?

Research-Gate: diagnostic theory and arithmetic falsification. Frozen once. No local tuning, promotion or weight update.

[Protocol](PLAN.md) · [Proof and scope](LAW.md) · [Reader](reader.py) · [Scores](grade.json) · [Exact collision](exact.json) · [Independent ranks](rank.json) · [FormalGen](kernel.json) · [Replay](replay.sh)

**All 105 ordinary three-field mixtures passed. No policy on this menu can guarantee recovery.** Two positive mixtures with no field in common have exactly the same 29 complex values. Their common readings form a 25-dimensional family. A separate failure of the adaptive selector cost six avoidable refusals.

![Two disjoint supports and the ordinary and adversarial results](fields.png)

## What changed from E17

Keep the seven imaginary quadratic fields and the gas line $\Re(s)=5/4$. Permit every nonreal class character up to inversion instead of supplying one wave per field. In order of discriminant magnitude the fields contribute 17, 11, 9, 4, 11, 20 and 17 modes. The active modes can have arbitrary real nonnegative weights summing to one in up to three fields. The 35 triples include all smaller supports as faces. The target is seven **field totals**, with absolute error strictly below $1/8192$ each. Under the promise that nonzero totals are at least $1/4096$, midpoint thresholding also identifies the active fields.

The exact choice of grid was ours. The first 26 queries use heights 4 through 104 in increments of 4. Choose one of 108, 112 or 116 after seeing that prefix. An error of at most $2^{-32}\max(1,|F|)$ in complex modulus is legal. Calibration and challenge construction are separate from per-packet acquisition.

## A single pair defeats every order

| Mixture | −1031 | −1039 | −1063 | −1087 | −1103 | −1151 | −1223 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 54 modes | 26.7376% | 0 | 0 | 0 | 0 | 33.7125% | 39.5499% |
| B · 31 modes | 0 | 31.2912% | 39.5166% | 0 | 29.1922% | 0 | 0 |

Weights rounded for display. Every mode within those triples has strictly positive mass. The [integer mixtures](obstruction.json) allow an identical noisy transcript at all 29 sites. The [right inverse](exact.py) bounds the correction to true weights needed for **exact equality** by less than $7.14\cdot10^{-14}$ per mode. The smallest weight exceeds 0.00847. The agreement concerns the entire infinite series at the listed heights. Nothing here makes the two analytic functions equal everywhere.

Each of the two supports individually has independent normalized columns. Jointly their dimensions are 53 and 30 in 58 real measurement coordinates. The joint difference map has full rank and the intersection meets both interiors. The dimension of the set of shared records is exactly **53 + 30 − 58 = 25**. A reply in its relative interior can be perfectly informative within either proposed support while leaving the support undecidable. This remains true for a neighborhood of the measurement table. [Proof and perturbation radius](LAW.md#the-exact-obstruction).

## The 126 anonymous challenges

| Acquisition | Three active fields | One field | Adversarial |
| --- | ---: | ---: | ---: |
| First 26 | 102/105 | 7/7 | 0/14 |
| Compass chooses reading 27 | 105/105 | 7/7 | 3/14 |
| Fixed ending at 108 | 105/105 | 7/7 | 7/14 |
| Fixed ending at 112 | 105/105 | 7/7 | 8/14 |
| Fixed ending at 116 | 105/105 | 7/7 | 7/14 |

For each triple the challenge used equal mode weights, a nonuniform integer pattern, and a case with one field at exactly the promised minimum. Every permitted mode on that triple was active. The same largest triple needed the last observation in all three sets. Across the 112 ordinary cases the worst certified midpoint radius was below **0.569 ppm**, with worst observed error below **0.331 ppm**. These are case-specific results. Adversaries were selected deliberately and their counts are not estimates of population frequencies.

The 14 adversarial inputs were two sides of a 26-query ambiguity, six cases targeting the three fixed endings, four with one common prefix and an ending-dependent rival, and two with the entire record in common. The reader certified two of the first pair and one of the four conditional cases. It abstained on every other adversary. All reported intervals, even the abstentions, contained the true shares. The [grade](grade.py) checks actual disk membership, price, answer containment, active supports, matched histories and the same decisions on identical prefixes.

### What went wrong with the selector

The Compass tried to minimize the largest remaining field gap. It compared two proposed mixtures matching the first 26 replies and required them to share some possible last reply. For more than four surviving triples it used the number of unresolved support pairs as a fallback. It could refuse after reading but always paid for the final site.

The [conditional solver](reader.py) kept the old bound when it got no usable dual for the joint problem. This is conservative for safety. As a ranking rule it can punish the best intervention. A provably empty joint problem means the query **eliminates** that rival. An inconclusive solver call does not. The two outcomes needed distinct treatment.

A [post-grade diagnostic](diagnosis.json) separately projected both surviving supports for each of the six fixed-ending traps. In all six cases **both other endings** had provably disjoint coordinate intervals. Even the smallest positive clearance exceeded 0.00246. The chosen ending in each case was precisely the one the rivals could share. The fixed counterfactuals confirm both other endings certified these cases. No updated reader was run or rescored. The all-29 pair would survive any selector repair.

## What 27 still means

1. [All 3,654 subsets of size 26](lower.json) have incompatible positive mixtures on a common centroid history. The smallest witnessed share gap exceeded 0.00362. This defeats any sure policy on the menu with 26 or fewer readings. It does not prove 27 sufficient.
2. Of 630 unordered support pairs including self-pairs, the three endings left 245, 265 and 230 pairs uncertified. For 244, 263 and 229 respectively [explicit noisy rivals](geometry.json) were found. The remaining uncertified pairs are inconclusive. The first conditional search and the first full-intersection search each found a witness, so no scan through 2,000 candidate combinations was needed.
3. [All 35 exact prefix ranks](prefix_rank.json) give a finer explanation. The largest triple can leave a segment and each other triple at most one point. With **unrestricted choice of a new height** and exact observations, only finitely many heights in a compact interval can be bad for that particular finite collection of points and line. The analytic argument also gives a conservative existence bound of 48 generic extra choices, still buying just one. This uses the written E17 independence argument and awaits external review. It is a theoretical extension, not a successful run at a new site or with bounded noise.
4. The more direct question is whether the observer can **certify a positive separation margin before buying the last reading**. It needs to price how many calibrated possibilities are offered, which of them are actually used and how accurately each is known.

## Evidence and cost

* The [plan](PLAN.md) was committed at `ee5c14742`. The calibration, geometry, common witnesses and reader were sealed at `819f9a26d` before challenge generation. The 29 heights were fixed in advance. The graph's [quadrature finding](../../../../../_refactor/handoffs/PRIMONSWARM-20261222125408.md) informed the two-coordinate pricing. The [Compass intervention note](../../../../../_refactor/handoffs/COMPASS-20261226070354.md) motivated checking the unchosen alternatives on exactly the same inputs.
* [Calibration](calibration.py) charges 2,581 calibrated complex values, 20,766 Bessel evaluations and 20,748 incomplete-gamma pairs. Split-theta integration checked 534 mode values at six sites including all endings. CatOS checked 448 principal counts. All 21 shared E17 entries agreed. The two expansions share class conventions and use analytic truncation bounds. There was no physical measurement, external evaluator or untrusted live source.
* The challenge release and grader use the calibrated centers with legal rounded perturbations and exact rational recipes. The reader only sees returned measurements and public calibration, including information about unresolved support pairs. Unused replies are accessed by the fixed controls after the adaptive decision. The callback is a code boundary within one process. The archive holds [observations](observed.json), [answers](answers.json) and [truth](truth.json) separately.
* Adaptive acquisition charges 3,402 unknown complex readings over 126 cases. Evaluating the full menu for every control uses 3,654 unique replies. The combined evaluator tested 5,118 support fits and made 2,772 linear programming calls. This includes the fixed comparisons. No elapsed-time advantage is claimed. Each additional table column has a real acquisition cost.
* Four complementary OpenCode Go DeepSeek Flash workers reviewed the proof, noise, negative controls and invariant. We used their signed-support and interval reasoning. Cauchy and polynomial shortcuts assumed different measurement laws and were discarded. Sol independently checked the perturbation step and pointed out the need to establish the two individual ranks. The [second checker](rank.py) recalculates the shared matrix residuals by integer sums and checks both ranks. This is an internal replication.
* [FormalGen](kernel.json) verified nine Lean statements about common histories, conditional incompatibility, interval arithmetic and counting. The analytic independence argument, positivity certificate, numerical tables and matrix-rank implications are outside those Lean statements. No priority claim follows.

Run `bash replay.sh` from this folder. The reference environment uses the Lab Python with NumPy, SciPy, python-flint, Lean and system matplotlib. Override `FIELDS_PYTHON` if necessary. Numerical solvers can return different valid optima in other environments. Replay compares the exact receipts on this setup. No additional measurements, tuned second run, model updates or changes to E17 were made.
