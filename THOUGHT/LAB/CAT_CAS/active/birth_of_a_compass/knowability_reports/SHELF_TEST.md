# Shelf · can learned feedback bring a previously unreachable document into view?

FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_shelf.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim

Research-Gate: diagnostic preregistration for compass-counterfactual/069

[Plan](../../../../_research/gates/compass-counterfactual/069.plan.json) · [Old transcript](draft.md) · [Why a new instrument can matter](umbra.md)

## A changing set of actions

Take a search service that accepts a seed handle or a signed linear combination of that seed and handles it has already returned. Each call returns the document with greatest dot product. No exclusion, offsets, fresh random vectors, labels, other documents or direct index access. The client can compute dot products between its handles. The service returns even a repeat. Goal at eight calls is to collect as many distinct members of the original seed's top eight as possible. A top-k service trivially gives eight. Only the restricted interface is at stake.

Use unique vectors in every bank, all with identical norm by adding one private orthogonal coordinate per handle of squared length C minus its public squared norm. C is 100000000. Public vectors are nonnegative. Raw handle replay always returns itself for a document, so the initial language of reissuing the seed and individual receipts gets exactly one relevant document. Signed mixtures are supplied operations. Training must determine how to use them. We credit separately an expanded span, learning a rule and beating an analytic strategy. Do not count a learned weight update as an irreversible invention.

## Fixed sources

Git 34a47d50d3b255caff92cc22436baf0d2b983bb0. Exclude the 48 blob IDs in draft.holo and draft_ledger.json, all AGENTS.md, nonregular entries and birth_of_a_compass. Select .md, .py and .lean blobs of at least 1536 bytes. Sort within each source by SHA256 of ASCII shelf/ followed by raw Lab-relative path, then by path. Exclude previously selected blob IDs globally. Use CAT_CAS/active for practice, first 192 as bank, next 128 as seeds and next 48 for development with that bank. Seal before loading either test source. Take 192 entries then 48 seeds from EIGEN_HOLO and then the same counts from FORMULA. No redraws. No execution of file contents.

Use the first 8192 bytes, lowercase ASCII tokens matching [a-z][a-z0-9_]+. Form the set of adjacent ordered token pairs. Join each pair with a single space. Map to a bin by the first two bytes of SHA256 as a big-endian integer. Use binary presence per bin. For m occupied bins set each public value to floor(9999/sqrt(m)), computed by integer square root of floor(9999 squared / m). Use zero for an empty set. Off-diagonal integer Gram entries equal the number of common bins times both values. The private coordinate never affects ranking for a fresh seed. Break ties by smaller bank index throughout.

Each action is the seed plus a weighted sum of distinct received handles, in first-appearance order. Clip each coefficient to [-8,8], round to nearest even millionth. Evaluate with exact integer dots. Repeats stay in history. This is a subset of the full old span tested below.

## Learner

Use CPU float64 PyTorch with seed 6901. At each decision start with zero coefficients and perform four sweeps with one shared affine(8,16), tanh, affine(16,1) network. Use default linear initialization except zero final weight and bias. For each received handle use eight inputs. Its dot with seed, dot with current probe (both divided by C), current coefficient, count of returns divided by 8, last-return flag, number of distinct handles divided by 8, maximum and minimum seed dots across seen handles divided by C. Add one quarter of the network output to each coefficient simultaneously per sweep. No prescribed sign, cancellation target, projection step, schedule by depth or special treatment of duplicates beyond the features. The original untrained controller can only repeat.

For each of 16 rounds collect all seven nonempty prefixes per practice seed with the installed program. In each prefix define the practice target as the original highest-ranked unreturned entry. Give both trainers the full practice Gram matrix for loss calculation. Use cross entropy over the entire bank at logits 64 times proposed dots divided by C with continuous coefficients during differentiation. Use eight full-batch Adam steps per round at 0.01, default other parameters, no resets and gradient norm cap 1. Record loss, rollouts, and test each resulting program on development, also including initialization. Restore through the carrier before each new rollout. Select highest development score, earliest tie. No training access to test. Rebuild from scratch and compare all on-policy training and development logs and weights.

## Alternatives

Repeat identical optimization and selection using fixed ideal histories of the first one through seven true neighbors in order. Include the on-policy first round and zero program. Include the best test total over every listed analytic alternative, deliberately giving this family the advantage of test selection.

Use normalized dots. For seen Gram matrix G and vector s of seed dots, try negative solutions of (G + cI)u = s for c in 0, 0.01, 0.05, 0.2, 0.5, 1. Try negative equal weights of total mass c times the maximum seed dot, for c in 0.25, 0.5, 1, 2, 4. Also project to cap each seen score at c times the minimum seen seed dot for c in 0, 0.5, 0.75, 0.9, 0.95, 0.99. For this last rival use 32 cyclic coordinate passes from zero on nonnegative penalties u, updating u_i to max(0, u_i + s_i - (G u)_i - cap), and send negative u. Use the same horizon and quantization. Include a cold replay without any saved installation.

## Counterfactuals

For each consecutive pair of first-time relevant hits, ask whether the second would be impossible if the first handle were withheld from the actuator while its data and all other evidence remained. Allow every real linear combination of seed and all handles before that pair. Project every bank item to its integer dot vector against those handles. Certify impossibility if the target projection is an exact convex combination of other projections with positive weight on an earlier index. If the target maximized any linear functional, every positive contributor must tie, so one would win instead. Find candidate supports using linear programming, re-solve and check all equalities with rational arithmetic. Count any unresolved case as zero credit. Require three such adjacent links in a row on eight seeds per family. This conditional claim need not survive a different earlier policy. Also replay live queries by direct integer feature intersections and the private diagonal, independent of the precomputed ranking matrix.

Report hit totals, repeats, development scores, certificate counts, costs, cold recovery and limitations. The learner gets explicit supervision on practice rankings and the power to mix. Freeze code before scoring, one registered trial and exact replay. Cap record at 900 process CPU seconds. Retain failures. The minimum useful margin is eight extra true hits per family. Stop this mechanism on either miss.
