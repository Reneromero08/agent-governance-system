# Maple · the Compass found both instruments and lost the cutoff

FRAME: readout
OFF-FRAME: supervised selection and scoring on a finite cross-encoder word task
CARRIER: catalytic_tape
REPRO: bash maple.sh check && python3 -B verify_maple.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover which anonymous measurements matter jointly
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied common reference order, labeled factorial calibration, no deployment

Research-Gate: diagnostic negative result for compass-counterfactual/084. STOP_LOCAL_TUNING.

**The learner found both necessary measurements among eight. It failed the registered transfer requirement.** Either instrument alone carries exactly zero label information. Together the frozen rule got 208/256 and 155/256. Replacing either input with an independent draw reduced both scores to exactly 128. The strongest shortcut got 223 and 251 at the same two readings per decision.

[Protocol](MAPLE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/084.plan.json) · [Verdict](../../../../_research/gates/compass-counterfactual/084.result.json) · [Gate counts](maple_pairs.json) · [Scored decisions](maple_results.json) · [Policy seal](maple.holo)

## One example of why a measurement can look useless

Two instruments each see one of the same two words through different encoders. Predict whether the words match. In the four combinations AA, AB, BA and BB, seeing A on one side is equally consistent with match and mismatch. This remains true even if that instrument reveals its word perfectly. The other six instruments vary independently. Their presence cannot help a rule missing either necessary source. The learner got arrays of 128 similarities per instrument and outcome labels. It never got the two word choices, the choices' indices, the device roles, their number of relevant inputs or the comparison rule.

Here is the first held-out Multi-QA bundle. Values are the frozen scores multiplied by 1,000. Rows and columns index the hidden word choices for illustration only.

| | Second A | Second B |
|---|---:|---:|
| First A | **1.464** | 0.603 |
| First B | 0.084 | **0.659** |

Both matches rank above both mismatches. The learned cutoff was **1.671**. Every cell was declared a mismatch. Across this bank the system rejected all 128 mismatches and missed 101 of the 128 matches. A receiver that can order alternatives may still be unreliable when it has just one case to judge.

![All 512 decisions against the fixed cutoff](figures/maple.png)

## How to find two useful measurements without scoring individual usefulness

An observation that recurs with both outcomes rules out an explanation based only on what was held fixed. Let D(i,j) contain all columns that changed between differently labeled rows i and j. A chosen set S supports a deterministic answer on the table exactly when

    S intersects D(i,j) for every i,j with y_i != y_j.

Necessity follows because an untouched pair would force conflicting answers to the same input. For sufficiency assign each observed S-tuple its common label. That proof gives a lookup on the observed support. It gives no decoder for new words.

[The learner](maple.py) uses such contradictions to prune subsets in increasing size. For example, fit rows 21 and 18 disagree in outcome but differ only on columns 2 and 7. Every viable explanation must retain at least one. Across five logged contradictions and a full consistency check, it found columns **2 and 6** (zero based). The independent full-factorial design guarantees uniqueness here. Flip either hidden choice while fixing every other measurement and the target reverses. A one-source and a three-source control under a fresh column permutation returned the corresponding one and three. These were selector checks only.

The selected operation at proposal 1665 (zero based) was `mul(sign(s2), center(s6))`. Write u and v for those profiles after subtracting the respective fit means. Kauri normalizes each child vector before composition. With N the Euclidean normalization using the existing small denominator floor, the rule predicts a match when

    mean( N(sign(N(u))) * N(N(v) - mean(N(v))) ) > 0.0016709933375157419

The product is coordinatewise. One instrument contributes a pattern of signs across 128 references. The other contributes relative magnitudes. This statistic is invariant to positive rescaling of either residual vector away from the numerical floor, and to simultaneous reordering of references with their fitted means. The frozen threshold and the sign convention can still depend on the encoder frame. Training supplied no equality, dot product, XOR or designated pair to the expression learner. The research team supplied full factorial variation, alignment by anchor identity, labels, the consistency algorithm, centering, vector grammar, scalar averaging, threshold fitting and search budget. The discovery is bounded by all of those choices.

The validation score was 31/32 after collapsing nuisance repetitions. Construction gave 95/96. These splits served selection. The [ledger](maple_search.json) holds all 2,048 draws in each search, including duplicates (1,133 distinct live trees and 1,289 flat). The flat search selected four columns. Every direct two-input challenger selected the same two columns as Compass.

## Transfer with the cutoff fixed

| Rule | MPNet to paraphrase MiniLM | Multi-QA MiniLM to all-MiniLM |
|---|---:|---:|
| Any one reading or majority | 128 | 128 |
| Compass | 208 | 155 |
| Independent replacement of either source | 128 | 128 |
| Rewire one source to a nuisance choice | 128 | 128 |
| Flat search over all columns | 207 | 131 |
| Row-centered cosine | 223 | 251 |
| Cosine after fit-mean subtraction | 216 | 129 |
| Raw cosine | 173 | 155 |
| Euclidean distance | 173 | 133 |
| Absolute distance | 172 | 129 |
| Ridge on products and absolute differences | 164 | 128 |

Each column counts 64 bundles times four word combinations. We checked every one of 64 distractor assignments per combination and divided raw correct counts by 64. Every live prediction was invariant across those assignments. One reading is a whole vector. These are neither 16,384 independent trials per bank nor two-bit answers. The calibration and test banks used disjoint words apart from the common references. A to B was the calibration pairing. Each test pairing reuses one model from calibration in addition to one new model. Wiring stays fixed.

Against row-centered cosine, Compass alone got 7 and 5 right, losing 22 and 101 respectively. Required margins were +6 per bank. Only MPNet met the 192 minimum and 64-decision causal loss requirement. The lost decisions were 80 and 27. Fair replacement averages keeping and flipping each original input while fixing the label. Rewiring to a nuisance choice also keeps the label. For both controls the missing original choice remains a fair independent bit, so chance is forced by design. These controls check access and leakage. They cannot certify autonomous invention. No further fitting, promotion or selection on these cases.

## What survived transfer?

[Independent reconstruction](verify_maple.py) verified the raw decisions for the learner and strongest comparator. **Post hoc**, comparing each of 128 true matches to each of 128 mismatches produced 15,592/16,384 (95.2%) and 15,777/16,384 (96.3%) correct orderings without ties. These are correlated pair comparisons, not classification accuracies. The baseline also led here at 15,672 and 16,381. Within 52 and 57 of 64 bundles both matches outscored both mismatches. Those counts were 55 and 64 for the baseline. Median live match scores moved from 0.002020 to 0.001194 across the test banks. No threshold was refit. Ranking exposes a distinction between relative evidence and an absolute decision. It cannot make up for a failed gate.

The novel question for a future mechanism is whether an observer can identify a reference measurement that calibrates its scale in an unseen frame before it receives any test labels. A monotone change of scale preserves order but can move scores across a fixed threshold. This is a possible explanation, not proof that a single rescaling resolves every error. The observed inversions rule out perfect classification by any increasing recalibration of the same statistic. A fixed centered cosine remains the comparator to beat.

## Custody and costs

- Preregistration db3a3183b, implementation f126d6fcd, development seal 6b15fe834. The [driver](audit_maple.py) recompiled from the 8,192 development rows and checked identical bytes before test access. Removing a saved program does not remove its training evidence. The .holo mechanism checks byte restoration. No model weights were altered.
- [Words](maple_words.json) and archived normalized vectors [AB](maple_AB.json), [CB](maple_CB.json), [DA](maple_DA.json). Each of the two development encoders processed 128 references and 448 other words. Each of the four transfer encoder runs processed 128 and 896. Archives total 11,928,902 bytes. Each development pass received 65,536 vector readings including repetitions. Per test arm and bank, the live program and pair baselines consumed 32,768 readings each, flat consumed 65,536, majority consumed none. The evaluator additionally checked the full tables and interventions offline.
- [Development](maple_setup.json) and [transfer including recompilation](maple_cost.json) used 15.23 and 37.74 process CPU seconds, 80.97 and 79.40 wall seconds, peak RSS 1,430,724 KiB. Each gate arm is charged 52.97 shared CPU seconds conservatively. The separate archived replay used 16.70 CPU and 23.46 wall seconds. These timings exclude interpreter startup and post hoc diagnostics. Run REPRO above, then `python3 -B plot_maple.py` for the figure.
- Two exploration, two audit and two fresh review jobs ran through OpenCode Go DeepSeek Flash, text only, no helpers or access to test answers. One draft treated label and sensor as changing together. The final implementation keeps the original labels fixed. Primary agent designed and implemented the study, checked all controls and made the decision.
