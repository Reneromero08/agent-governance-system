# Sorrel · can a steering failure teach the next experiment?

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_sorrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn which failure to turn into a new controllable direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic key edits at existing projections, no training or language performance claim

Research-Gate: diagnostic preregistration for compass-counterfactual/081.

[Larch](larch.md) reconstructed every new row from occasional full measurements. Here there is no live calibration. Work in a basis-free intervention port. Only previously returned edit vectors, their real linear combinations and the zero edit are executable. An experiment can request the vector representing a linear combination of score changes (a pull), or execute an available edit and read the score changes (a push). Both cost one. This models a controller with gradient access through a port. It is a stronger interface than forward-only Eigen training. Include a comparator that spends the full budget directly on pulls. No reward for mere span growth.

## External objective and station

Use the existing MultiHeadComplexAttention with geometric concat and MultiHeadComplexAttentionV2 with geometric initialization. Four heads. Development uses d=16 for two modules, concat seed 86100 and v2 seed 86101. Transfer uses d=32, each holdout suffix through suffix+31. torch.manual_seed immediately before each module creation. Use float64 projections of the initialized weights. Use the first d/4 distinct terminal token IDs in test then train from build_code_token_dataset(seed), supplemented in dictionary order if needed. Encode using the R3 hash formula with the first two randn vectors from a fresh CPU generator seeded by seed+50000 and the native 0.73 and 1.19 factors. For v2 use its native frequency formula at position 3. Use float32 encoding before converting to double.

At each of these queries and each head add the same complex edit x to one past key input before K, with all queries and competing keys fixed. The increment of the log attention odds against any unchanged unmasked key is the real Hermitian score against Kx, scaled as in attention.py. Flatten in head-major order to give the real linear response A x, stacking real then imaginary inputs. The learner gets dimensions and its own calls only. Push via native Q,K and Hermitian scoring. Pull via the corresponding real adjoint. No raw matrices, inputs, seeds, mode or wiring in the learner. Verify adjoint, scores and restoration. This tests steering of attention, with no claim for token quality. Unit Euclidean budget. Maximize the minimum of d increments. Zero is admissible.

For any orthonormal command matrix X and observed Y=AX the best attainable margin is the distance from zero to the convex hull of the rows of Y. Minimize ||Y^T p|| over probability vectors. Normalize Y^T p to obtain a command if this norm is positive. Fall back to zero for negative achieved margin. Use the same deterministic convex solver in all arms, including on the full map after sealing. Check dual and achieved full margins within 0.000005 relative and a positive full margin. A full solve is the audit ceiling and costs d row pulls if done online. The first edit can fail on some heads even if the joint problem is feasible.

## One induction and one transfer

Acquire both development maps via d unit pulls each. Run a real-valued recurrent program on them. First pull the uniform direction. Orthogonalize each requested direction against earlier pulls and normalize. On degeneracy below 1e−9 use the least represented coordinate, first tie. Orthogonalize each answer against every old edit, normalize, then push that new command. Use two passes for orthogonalization. The new scores and all earlier readings remain available. For each new pull the recurrent state begins with the most recent score vector. Apply a shared list of instructions from scratch to the accumulated transcript. Each instruction combines the current state with one of

- latest pushed scores, most recent requested unit pull, best attainable scores to date, row norms of Y, sum of its columns, most recent dual weights, or all ones.

Normalize each argument by its RMS with floor 1e−12. Try sum, both differences, product, pointwise minimum and maximum. Then try identity, positive part, absolute value or tanh. The resulting state specifies the next pull. Training starts with no instructions and uses the mean final achieved ratio after six rounds on the two development maps. At each step replay every one-instruction extension, append the highest scoring strict improvement above 1e−8 in listed order with first tie and stop if none. At most four additions, 672 extensions. Freeze a single .holo program before transfer. This supplies the action interface, objective, optimizer, grammar and training search. It does not supply a particular update or an independent research objective. Charge 32 development calls to each family even though shared. Report training CPU and candidate count.

Each transfer gets six live rounds. Retain and score the best feasible margin through the final round. Evaluate these independent strategies at both six and seven rounds with the same initial direction, orthogonalization and solver.

- Initial program, least represented coordinate, Gaussian fixed stream from default_rng(55), single worst current score, current restricted dual, and unmodified last score (the initial program also gives a Krylov control).
- Regularized Gram completion. Set G=YY^T, P the projector away from earlier pull directions. Estimate AA^T by G + c P for c equal to mean squared length of the original pull answers times 0.25, 0.5, 1 or 2. Use the minimizing probability vector for this estimate to request the next pull. Also use the unconstrained solve against ones at scale 1. The Krylov span covers conjugate gradient directions for equal increments in exact arithmetic until breakdown. Report breakdowns.
- Fixed and random pull-only batches. With 14 pulls, take uniform plus coordinate contrasts, or uniform plus Gaussian contrasts. Use the minimum norm convex combination over the observed uniform-plus-contrast subspace with nonnegative weights. Include a 14-coordinate average. No push data to choose a better combination.

For the pull-only uniform-plus-contrast solves use the uniform command as fallback if a solver fails. Keep the better dual objective of feasible candidates. A method cannot use true scores for selection. Score the strongest complete family average. Six live rounds and induction cost 416 calls per family against at most 448 for each rival. Charge final scoring, full solve, reinstalls, counterfactuals and replay separately. Save the learner and competitors' decisions before full-information grading. Replay every live choice from returned data alone and verify all arm ledgers. Stop on discrepancy or numerical failure. One acquisition and one verification, each at most 1800 CPU seconds. Stream sealed per-case data before opening grades. No retuning.

## Link test

All six rounds happen at the same time in every arm and all prior evidence is retained. For rounds j=2..6 count a link only when all of these hold.

1. Before pull j the optimal margin in the old span is below 80 percent of full. The new response expands that span and the best margin rises by more than 0.001 of full. Reflect the input across the old span, keeping every earlier pull and push fixed. The new pull must change. Under this alternative the average of the original and alternative responses is exactly the old-span projection. Therefore no one command, even with arbitrary coordinates, attains 80 percent on both.
2. Independently reflect the output about the span of pulls up to j−1 and pushes strictly before j−1. This preserves every prior answer including the last pull, while allowing the last push to differ. Recompile using that changed reply. Require sine distance above 0.05 between the new and original next pull directions. This witnesses sensitivity of the question. A different controller may bypass it.
3. Realize both alternative operators with the same query projections and changed complex K weights by solving the per-head linear systems. Check earlier native answers and new differences, full operator relative error below 1e−8 and restoration. Countermodels may use other finite weights than random initializations. The claim is for the unrestricted projection class. Exclude any uncertified link. All decisions can be recompiled from evidence. Also report stored-program deletion with training evidence retained, prefix depth, failure to repeat the old-span repair, and a cyclic wrong-command sham.

Three consecutive links are evidence of recursive access only. Compare with analytic chains separately. A controller executing a fixed learned update does not receive credit for autonomously inventing successive update rules. A competitive miss retires the mechanism even if causal access is strong.
