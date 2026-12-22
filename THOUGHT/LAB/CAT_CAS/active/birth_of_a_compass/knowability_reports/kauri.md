# Kauri · different messages can get different replies and still share a guess

FRAME: readout
OFF-FRAME: active cross-encoder retrieval from reference similarities, 16 binary answers
CARRIER: catalytic_tape
REPRO: bash kauri.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compose experiments from communication failures across independent encoders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite candidates, no deployment or unconstrained communication claim

Research-Gate: diagnostic negative result for compass-counterfactual/083. STOP_LOCAL_TUNING.

**Compass identified 295 of 512 messages. The best simple alternatives in each bank identified 304.** Its questions produced 507 distinct 16-bit answer histories across the four galleries when counted separately. The receiver returned just 366 distinct guesses. Shuffling parent outputs during learning yielded exactly the same final program and all the same transfer decisions. Zero cases passed the test for autonomous invention.

[Preregistration](KAURI_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/083.plan.json) · [Verdict](../../../../_research/gates/compass-counterfactual/083.result.json) · [Paired totals](kauri_pairs.json) · [Decisions and controls](kauri_results.json) · [Program and training ledger](kauri.holo)

## What a bit told the receiver

Each sender knew one message vector and 128 reference vectors. Each question compared a weighted sum of reference similarities with a threshold. The receiver had the candidate profiles in its own encoder and both reference Gram matrices. It saw no candidate profiles from the sender. A new blinded order prevented using row numbers. Every trial started fresh. The two banks used disjoint sets of words, distinct from development and reference words. There were 128 possible words in each gallery. Model training corpora may contain any of them.

| Sender → receiver | Compass | Best comparison | No feedback to question selection | Flat synthesis | Raw sign ceiling |
|---|---:|---:|---:|---:|---:|
| MPNet → paraphrase MiniLM | 96 | 101 | 96 | 85 | 3 |
| Multi-QA MiniLM → all-MiniLM | 199 | 203 | 177 | 195 | 254 |

Each row is out of 256. On the first bank, greedy contrasts and the posterior variance direction tied at 101 with whitened prediction. Against contrasts Compass alone got 45 correct, contrasts alone got 50. In the second bank the single-generation search won. Compass alone got 33 and the comparison alone got 37. The registered requirement was 13 *more* correct per bank, alongside eight causal rescues and at most one surviving sham. Both banks missed the margin and had zero qualifying rescues. The second bank also failed the required starting-language check. The zero scored sham count is vacuous on an empty rescue set.

**What did feedback change?** On MPNet it recovered 50 targets and lost 50 others. On Multi-QA it recovered 55 and lost 33, a net 22. The no-feedback receiver still decoded the actual replies. Its planner used a uniform distribution instead of updating question selection. Both cyclic controls, shifting the target and shifting the reference correspondence, gave zero correct on both banks. These are fixed controls, not estimates of chance accuracy.

## What the first language could never do

All 128 uncentered reference signs together distinguish only 2 and 1 groups in the MPNet galleries. Any adaptive policy restricted to those signs gives the same transcript within each group by induction. It can therefore get at most three identities correct over that bank. Weighted questions with thresholds reached 96, so changing what a question can express mattered here. Simple affine comparisons also crossed the boundary. On Multi-QA, the complete raw signs distinguish 128 and 126 groups. The first gallery has no collision at all. Hence a poor 16-query raw score there cannot establish an insufficient primitive language.

## What the learner generated

The [search](kauri.py) received arithmetic operations, reference matrices, predicted signatures, probabilities and past directions. I supplied whitening, likelihood updates, a noise-metric projection away from earlier probes, weighted-median thresholds, random expression growth, failure scoring and the promotion rule. A development error selected a target and its mistaken alternative. Six expression mutations competed on predicted separation for that pair at a sampled point on the path. The chosen trial was evaluated on 73 construction and 64 internal validation examples. An accepted program could become an input to the same loop. The validation set was reused for selection. Only the disjoint transfer scores grade the outcome.

The live search accepted a sequence 0 → 1 → 2 → 3 → 8 with validation counts 13, 18, 35, 43, 44. Trial 57 arose while investigating a mistake made by 8. Its expression has **no parent call**. It recovered 13 validation cases and lost nine, reaching 48/64. The flat search also reached 48. This is the difference between an earlier error motivating a search and an earlier capability being necessary to the solution.

Trial 57 selected `mul(white(mass), positive(best))`. It divides candidate profiles into two groups using a singular direction for the current step. It forms the signed probability-weighted sum of the centered predicted profiles, whitens that vector and multiplies it elementwise by the absolute centered profile of the leading candidate. The wrapper normalizes the inputs, removes earlier measurement directions and sets the threshold. Prediction whitening was chosen on the construction split. The shared decoder approximates bit probabilities by a Gaussian projection noise model, floors likelihoods at 0.005 and normalizes the resulting scores.

The independently recompiled search and direct expansion reproduced the learned schedule. Trial 57 also won after shuffling reusable outputs. Deleting intermediate outputs during development gave 75 and 166 correct on transfer after ordinary expansion of its chosen syntax. Because the live winner has no reusable ancestor there is no winning parent edge to delete. The opposite-branch witnesses in the ledger show that a changed answer could change a useful next partition. They cannot by themselves establish invention.

## Where identity was lost

For one frozen deterministic arm let U count distinct reply histories, V distinct final guesses and W correct targets. In each gallery V ≤ U because the same answers to a deterministic policy lead to the same guess. W ≤ V because every true identity occurs once. The [independent audit](kauri_audit.py) checks both statements for each scored message, reconstructs the raw-sign groups from the archived embeddings, verifies blinded order and recomputes paired differences.

| Four independent galleries | Targets | U | V | W |
|---|---:|---:|---:|---:|
| MPNet 1 | 128 | 125 | 77 | 53 |
| MPNet 2 | 128 | 128 | 79 | 43 |
| Multi-QA 1 | 128 | 128 | 104 | 96 |
| Multi-QA 2 | 128 | 126 | 106 | 103 |
| Sum within galleries | 512 | 507 | 366 | 295 |

Of 217 errors, five are unavoidable if a decoder has only the fixed reply history and gallery. Merging different histories into the same guess reduces the ceiling by a further 141. The remaining 71 are the gap between the number of guesses used and the number correct. This is an accounting identity. A decoder achieving 507 would need a label assignment the learner does not have. Random codes may also be distinct. The measurement that matters next is whether two different reference systems can independently predict the *same identity* for each reply history before any labels are revealed. An oracle lookup on the scored messages would invalidate that test.

## Costs, custody and replay

[Driver](audit_kauri.py) · [Offline launcher](kauri.sh) · [Development embeddings](kauri_development.json) · [MPNet bank](kauri_bank_CB.json) · [Multi-QA bank](kauri_bank_DA.json) · [Development cost](kauri_development_cost.json) · [Recompilation and transfer cost](kauri_cost.json)

- Plan `f452ff308`, implementation `4c7f71bab`, learned seal `45ae8bd85`. No test word was encoded until the seal was committed. All four offline snapshots are pinned by revision and weight digest. A pre-calibration dummy test caught a tuple/list serialization mismatch which was fixed before the implementation commit.
- Each training pass scored 2,880 mutation candidates across five search conditions, with 480 full expression evaluations. Each condition used 212,624 simulated development replies including its starting policy. Four decoder calibration runs added 4,672. This is 1,067,792 simulated replies per pass on the same 137 paired development identities. The 128 paired references are separate setup. Recompilation repeats this cost. The scorer also uses those available rows for counterfactual partitions.
- Each transfer arm used 4,096 reply bits and 2,113,536 reverse bytes per bank. A message sends 16 requests of 516 bytes each, so a raw embedding would be cheaper in total bytes. All 51 arms per gallery including controls and duplicates used 417,792 reply bits across the four galleries. Setup includes the two 128 × 128 reference Gram matrices and the local gallery profiles. The scorer's extra checks are offline.
- The cost table charges each arm the whole shared 78.31 CPU seconds for development and the paired pass as a conservative upper bound. Wall time inside the two drivers was 54.19 and 69.16 seconds, peak resident memory 987,456 KiB. The independent process replay took another 40.01 CPU seconds and 40.08 wall seconds. Timings exclude interpreter and module startup.
- REPRO reconstructs the development seal from the archived normalized outputs and regenerates all decisions, question digests, packed answers, witnesses and gate rows. It checks byte equality. It does not redownload or run the encoders. Run `"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B kauri_audit.py` with NumPy available for the separate accounting check. No deployment weights changed.
