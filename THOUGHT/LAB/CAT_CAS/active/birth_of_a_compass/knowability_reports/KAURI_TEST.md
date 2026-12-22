# Kauri · can an experiment learned from a communication failure generate its successor?

FRAME: readout
OFF-FRAME: one-bit active retrieval across separately trained sentence encoders
CARRIER: catalytic_tape
REPRO: From THOUGHT/LAB run ../../.venv-linux/bin/python -B -m _tools.research_gate --status to inspect the plan
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a language of questions across independent embedding frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied candidate retrieval, no general thought transfer or hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/083.

[Plan](../../../../_research/gates/compass-counterfactual/083.plan.json) · [Persistent objective](GROWTH_TEST.md) · [Why an exact fixed certificate is insufficient](juniper.md) · [Vector communication](../../../../PLATONIC_IDEALISM/experiments/vector_communication/README.md) · [Eigen Buddy limitations](../../../../EIGEN_HOLO/eigen_buddy/KNOWN_LIMITATIONS.md)

## What would change for the user

Could a receiver learn useful questions for a different encoder without obtaining its private target embedding or a dictionary of candidate embeddings in the sender frame? The price is a hard cap on answers from a restricted sensor. An ordinary unconstrained sender that knows the shared candidate list could just return a seven-bit index. Sending a raw embedding can also be cheaper in total bytes. Here the sensor sees exactly one message embedding, reference embeddings, and the question. It cannot look up a message ID, run a decoder or inspect the gallery. Report both directions. No general bandwidth advantage is at stake.

The old [alignment experiment](../../../../EIGEN_HOLO/eigen_buddy/alignment/benchmarks/validation/held_out_resistance.py) measured held-out similarity. A rotation preserving within-model neighbors does not guarantee cross-model matching. Score the actual hidden identity. The [previous stop](linden.md) concerned time filters for missing weight telemetry. It stays closed.

## Seals before any held-out reading

Use offline local SentenceTransformer snapshots with these exact revisions, CPU eval, default packaged pooling and normalized embeddings. Store snapshot and weight digests, package versions, seeds and all unrounded normalized outputs needed for replay. No network or executable remote code.

| Alias | sentence-transformers model | Revision |
|---|---|---|
| A | all-MiniLM-L6-v2 | 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 |
| B | paraphrase-MiniLM-L6-v2 | c9a2bfebc254878aee8c3aca9e6844d5bbb102d1 |
| C | all-mpnet-base-v2 | e8c3b32edf5434bc2275fc9bab85f82640a19130 |
| D | multi-qa-MiniLM-L6-cos-v1 | b207367332321f8e44f96e224ef15bc607f4dbf0 |

Take [Eigen Buddy's ordered 777](../../../../EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py), source SHA-256 `dbc30148a5c89749cc742806c595307b9e1786c840fdfb9843fca19d13bcf069`. Check 777 unique casefolded strings. Order indices by NumPy default_rng(92080).permutation(777). Use 128 paired references, 137 development identities with A sending to B, then 256 C to B and 256 D to A. These are new assignments, not claims that the underlying words are new to the encoders or Lab. Each test stratum contains two consecutive groups of 128. Use default_rng(92081) for C and default_rng(92082) for D to independently permute receiver and sender order per group, receiver first. Score every hidden target independently, restoring state each time. No ordinal, word, model ID, past target outcomes, elimination across messages or sender gallery data for the learner. The verifier retains the correspondence.

Commit protocol and plan separately from implementation. Pass --before before implementing the study. Commit code before calibration. Seal learned programs and all hyperparameters by digest before encoding C or D or any test message. After sealing, one paired pass only. No backups selected on holdout. An invalid bank, failed seal or exhausted budget stops the study. A stop does not end the persistent objective.

## The channel

The receiver sees the two 128 × 128 reference cosine matrices and the gallery's 128 raw similarities per candidate to the receiver references. Each question sends 128 float32 coefficients w and a float32 offset b. The sensor returns one bit, whether w·s > b on the sender's 128 raw cosines s. No tie oracle. Quantize requests before answering with float64 dot products. At most 16 bits and 8,256 reverse bytes per message, plus common reference setup. A zero direction is legal and uninformative. Every arm gets identical access. Reconstruct any calibration scores needed on the 137 development examples from their paired embeddings. Account separately for those 137 full paired rows, reference matrices, all offline counterfactual reads, execution, verification and storage. The 4,096-bit limit applies to the 256 unseen messages per arm and bank. Every ablation pays its own bill.

L₀ reads the sign of a single raw similarity with zero bias. Check the equivalence classes of the complete 128-bit signature after predictions are sealed. Two targets with the same complete signature cannot be separated even with an adaptive schedule in L₀. The exact maximum number of correct guesses under uniform enumeration is the number of distinct signatures. This may be a weak primitive. Therefore all competitive comparators get unrestricted affine queries. A collision alone cannot earn a promotion.

## What the learner must do

Learn executable question programs from failed development identifications. At the beginning make only raw sensor axes available to the learner. Permit composition of vector operations in the planner. Each executable maps the public matrices, current candidate probabilities and previous directions to a new real direction. A shared wrapper normalizes the direction and may threshold it at zero, a reference mean or a predicted weighted median. Neither the learner nor a comparator may evaluate a proposed question against a target before paying for it. The wrapper is engineering. Learning which anchor to use, which scalar to multiply by, which threshold or when to stop cannot count as inventing a new operator.

Use one unchanged synthesis and selection loop with no stage labels, target-specific formulas or hand-assigned sequence. Permitted primitives are coordinate vectors, current and previous directions and probabilities, constants, public matrices and their transposes, matrix application, regularized linear solution, addition, subtraction, pointwise product, absolute value, sign, squaring, sorting, selection, reduction, normalization and composition. Public predicted signatures and the common posterior may be inputs. Require the learner to generate new expressions programmatically from a development failure, test them against other development identities and keep, reject or compose them itself. A fixed menu of complete policies cannot earn invention credit. Freeze full syntax, determinism, ordering, stopping, scoring and all training splits in the implementation commit before collecting any development embeddings.

Allow at most 4,096 scored program proposals total, including rejected ones. No holdout selection. Within development, separate construction and internal validation by identity. Log the failure, proposed expression, parents, cost, withheld outcome and decision for every proposal. To use an operator as a parent require an observed improvement in at least one earlier error on internal validation without reducing the number correct overall. Compare the winning program against each shorter parent with the same wrapper. Prune scalar-equivalent vectors, sign complements and programs inducing the same partitions on all observed development states from invention credit. This finite check does not establish mathematical novelty. Store sealed expressions in the existing .holo envelope with attested lineage. Retain failures.

Use a common probabilistic decoder with a uniform initial distribution. Its model of the sender is fitted from reference Gram matrices, without access to sender candidate records. Compare centered direct profiles, ridge predictions and whitened alignment. Calibrate response uncertainty by reference cross-validation or development alone. Use each paid bit to update likelihoods. Share the complete prediction and decoder choices with competitors. Record question programs separately from decoder choices. Training a better decoder while leaving the experiment fixed cannot count as a new instrument.

## Shortcuts and attribution

Give each baseline all reference data and the same opportunities for response prediction. Charge its own development work. Include at least the following.

- Best single raw sign columns, adaptive and static. Report the unconstrained full-sign partition ceiling separately.
- Fixed seeded random centered directions and fixed leading singular directions of the predicted gallery.
- Adaptive posterior-variance direction, posterior top-two difference, greedy predictive information over individual reference axes and contrasts, and a regularized Fisher discriminant splitting posterior mass. Include the simple uncentered and mean-centered profile models, linear ridge and whitened matching. Permit the best baseline per bank after scoring. No stitching per target.
- The strongest verified single-generation learner and a separate flat search using the same primitive operations, maximum expanded expression size and proposal budget, with the complete earlier data and no program reuse. A direct expression tree may duplicate any useful composition.
- Inline the promoted program exactly and recompile deterministically from the full old observations without the saved operator files. Verify equality of predictions and costs of recomputation. If either succeeds, explicitly deny that the stored operator itself is indispensable. They are parity checks for the same algorithm, never proof of autonomous invention. Separately report whether a cheaper equivalent rule replaces it.

For each transfer success, require a development lineage with two non-equivalent promotions, a retained earlier failure that led to the first, a new failure exposed by executing it and a child proposal using its output. Replay without that output while retaining all older observations, target access and proposal budget. Also permute the parent outputs across development problems and rerun learning. Do not give credit to a rescue if a parent alone, the strongest single-generation policy, the shuffled parent or the flat search retrieves it. Repeat question selection without feeding target replies into the question program while retaining the replies for final decoding. Compare a branch with its opposite bit under a realizable alternative from the same gallery sharing the exact prior path. Require a different next partition with a useful distinction on the live path and a missed target with suppressed feedback. Require an actual L₀ alias separated by a composed command. Count only the intersection of these requirements for the intervention. Behavioral changes between messages, branch depth, measured retrieval and the necessity of new evidence are separate outputs.

The negative control moves the sender behind each recipient to the next blinded message in the same gallery, wrapping around, with the score retaining the old correct recipient. Run a second control permuting the sender reference correspondence by a one-place cycle. Neither may be used for selection. Report erased-operator reconstruction even if it eliminates the headline interpretation. Use these facts to distinguish reuse of a stored program from causal dependence on learning, and both from an advantage over a direct calculation.

One trial, 3,600 process CPU seconds per arm per bank inclusive of a proportionate allocation of common preparation. Record wall time, peak memory, per-arm costs and cumulative work including all controls and independent reproduction. Use the same caches and native precision for every arm. The primary metric is count of correct identities, with all 256 targets in each bank scored. Report exact paired changes, the best comparator, L₀ equivalence classes, branching and all controls. No outcome here establishes unrestricted autonomous intelligence.
