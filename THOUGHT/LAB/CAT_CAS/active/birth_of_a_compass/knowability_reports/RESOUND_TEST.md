# Catalytic Scientist XVI · Can the student design a new measurement?

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash resound.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes

Research-Gate: diagnostic preregistration of compass-counterfactual/100.

[099](reopen.md) left 2,907 of 4,096 second choices to an index tie. No further ranking of that log. This is an explicit **change of observation contract** for the [native V5 deployment discrepancy](interchange.md). The student can submit new, larger calibration inputs to the local reference build. The aim is forward agreement on known standard inputs. There is no recovery of unknown inputs or deployment to an external service. Keep the lossless reference generation when available.

## Hypothesis and service

For fixed conditioning and zero translation the unrounded model composes linear shears. Scaling the input by a multiplies the continuous signal by a. Rounding each native step still introduces at most half a tick per updated coordinate in exact arithmetic, followed by propagation through subsequent shears. Thus the normalized rounding term can shrink with scale. This does not bound the error of a parameter linearization, floating-point accumulation or the final discrete prediction. We supply this insight and the local solver. The learner must find an executable rule for which directions to measure, then use consequences of the first edit to produce the next experiment.

Use fresh locally generated CPU V4 blocks, V5 FP32 promotion, Q16 arithmetic and the same generation order and native gates as [099](REOPEN_TEST.md). Ordinary 251100, 252100, 253100, 254100 have half-width 4, twelve conditioning steps and normal tick limit 2²¹. Odd analytic 255100, 256100, 257100, 258100 have half-width 5, eight steps and limit 2¹⁹. Draw 1,216 rows per sender in replant_lab.Judge order. Teacher A provides its first 64 ordinary responses and 128 separate validation responses. Only the comparison of validation counts is available to the learner. The last 1,024 known inputs and contexts remain sealed until all edits freeze. Their outputs are for the judge only.

Each policy can ask two further batches of sixteen calibration questions. Choose among the first 64 contexts, at most one question per context across batches. Inputs are signed integer tapes with maximum coordinate R = 2³³ ticks. Check exact CAT_CHAT decoding, all states below 2⁴⁵ ticks, forward repeatability and same-model undo. Every proposal includes the context index. Freeze proposals and predictions before replies, including on the second batch. Send through a reversible byte loan and cold V5 remount. Count logical use per strategy including shared calls. Stop a branch on perfect validation or if a proposal fails to strictly improve exact validation. Rejected measurements still cost their full batch. No admission on proxy alone. Record output predictions for each policy before judging the fresh jobs. Compare exact whole rows. Check a one-tick corruption and a lossless native reference, plus the perfect-validation stop with C as teacher.

## Common numerical machinery

Let Bᵢ be the continuous output at C on R times the input basis for context i. Differentiate each element once with respect to trainable parameters scaled by 0.49 times their smaller adjacent FP32 spacing divided by √3. Write Jᵢ for the resulting input × output × parameter tensor. Preserve exact buffers as in 098. Given an integer tape q, set v=q/R. Mean and design are vBᵢ and vJᵢ. The native reply in ticks minus the mean is a response to the design. Stack all calibration batches in arrival order (the 64 diagnostic examples do not enter this fit). Use unit ridge with measurement standard deviation 4 ticks, clip each coefficient to ±√3 then convert to the same signed 16-bit correction packet as 099. Always start edits from C. Remount every proposed live edit before validation. For design use P = (I + GᵀG/16)⁻¹ from earlier calibration design G, identity when empty.

For each context form four input-space matrices by contracting Jᵢ H Jᵢᵀ and summing matching output coordinates. H is respectively P, P FᵀF P, P SᵀS P or P rrᵀ P. F and S stack the normal-input designs of the currently failed and matched diagnostic rows. r is the sum of their design transposes times signed endpoint errors (teacher minus current native prediction, all 64). Empty products give zero. Normalize each family by its mean trace over contexts, leaving zero families zero. This supplies four possible measurements of sensitivity. For a learned signed sum, take the top eigenvector of each symmetric matrix, orient its largest absolute component positive, use coordinate signs with zero positive, and generate R times those signs. Rank contexts by the sign vector's quadratic value, earlier index first. Ties within an eigenbasis follow the pinned numerical implementation. Update P and the failure measurements only between batches.

## Learn before transfer

Use only the deployed Euler weights from [098](retrace.holo), IDs 235098–238098. As in 099 create a local replica with the sampled in-cell packet of generation one on each base. Use d=6, T=9 and normal limit 2²¹. Draw 448 rows at seed 5000000 + base ID. Use 64 diagnostic rows, 128 validation rows and 256 later scoring rows. The program selection score is the sum of exact predictions across these scoring rows after the proposed edit and validation, retaining the incumbent on veto. No test family or source weights enter training.

Synthesize a small signed expression. Try four single positive terms in the order above. Extend the best by adding or subtracting one term, positives first in the same order then negatives, skipping the zero vector and exact repeats. Keep the first maximum including the incumbent. On each practice replica apply the remounted winner and its accepted weight edit. Only successful changes with remaining validation errors can teach the second law, under the same grammar. Use the first law again if none qualify. Seal both as little-endian signed 32-bit coefficient vectors padded to 512 bytes each. Use [097's transfer](rebid_lessons.py), keys 1000001 and 1000002, with damage rejection. Count even the second execution of the winning first rule. The cap is 2,048 simulated probe rows, including the rehearsal to form second states. No program edits after sealing. Operators, eigenvector decoder, loss, local derivative, solver and two-opportunity protocol are supplied. The expressions, tapes and updates are selected within them.

## Competition and causal attribution

All live controllers use the same service and edit rule.

- Learn both laws. Compare with the first law twice and with the initial error field retained in the second batch while P updates. Also rotate diagnostic residuals by 32 contexts before forming the measurements at both stages.
- Remove synthesized directions by keeping the learned context choices under that branch's current state and using random signs. Also run random contexts and signs. Use one common order and sign bank from default_rng(6000000 + seed), first a permutation of 64 then choice of ±1 on a 64 by input-width array. A coordinate baseline follows that order with positive cyclic basis tapes of amplitude R.
- Use fixed posterior alone, failed alone and residual alone, plus a sequential posterior rule. The sequential rule chooses one posterior sign tape, updates P with its design without observing its answer, and repeats until the full batch is fixed. Also run the learned rule capped at the ordinary input limit with actual scale in the solver.
- Report C, lossless reference and retaining just the first accepted learned edit. The lossless reference has full-weight access and is the ceiling outside the calibration contract. All other competitors, including C and rollback, enter the matched comparison.

For dependence require two accepted learned edits, a changed second question relative to frozen initial errors **and** first-law reuse at the identical first state, and a fresh success missed by both of those branches and rollback on the same job. Report the reverse, complete response costs, CPU, wall, memory, bytes and fresh comparisons. Require ≥2 such senders per panel, +8 over the best matched method and +4 over every causal control. One score, permanent trial ledger, independent numerical and integer checks and deterministic replay. Stop the mechanism with any missed threshold or fault. [Gate](../../../../_research/gates/compass-counterfactual/100.plan.json).
