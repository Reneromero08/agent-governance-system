# Catalytic Scientist XII · Can a failed return improve the next thousand?

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only

Research-Gate: diagnostic preregistration of compass-counterfactual/096.

[095](chisel.md) exhibited distinct originals compatible with the same three replies on one tape. A single sender must explain **every** loan. A proposed return q always gives a training pair (q, A(q)), including when rejected. A learned change in a shared weight can move a rounding decision on an unrelated loan. This changes the observation across rows. [Primon's adaptive control](../../../../_refactor/handoffs/PRIMONSWARM-20261226051144.md) also distinguishes separating a pair from resolving the required decision. A fitted proxy here cannot certify a return.

## Frozen access and costs

Reuse [095's](CHISEL_TEST.md) CPU V4 A, rounded V5 B, canonical C, distribution, protocol for exact sender checks, CAT_CHAT and zero translation. Fresh OS-random captures with 2,560 rows each. Euler 219096, 220096, 221096, 222096 with half-width 7, ten steps, limit 1048576. Analytic 223096, 224096, 225096, 226096 with half-width 6, six steps, limit 524288. Use replant_lab.Judge's deterministic conditioning and original generation in that order. Only the judge knows the original tapes and author. No cross-arm information. Give the solver the visible row batches, C and measured pairs. No old generation during inference. Keep the old generation if available in practice.

Exactly one live forward challenge per tape per policy. Each question must be a proposed original. Earn every success including early ones. A release requires equality at the entire endpoint. Verify with the original independently. Count live rows, hypotheses, fitting, conversions, archive, packaging, RSS, CPU, wall and replay. Shared computation is logically charged per arm. Each query uses the inherited 256-byte CAT_CHAT transport, each reply 16d bytes. Store learned parameter edits as signed 16-bit units (32767 per radius) in CAT_CHAT frames with 32 values per 256-byte frame, at most 20 per update. Move through a restored byte loan and V5 cold remount before use. Rebuild candidate models from C. Preserve C for rollback. No live installation or historical model edits. Same service and local resource caps, no speed claim. One score and deterministic verification only. Reject wrong manifest, counts, roles, indices, duplicates, overrun, nonreproducible programs, one-tick false positives or broken undo. The archive and receipt bind each wave before its replies.

## One controller, three waves

1. Rows 0–511 all attempt the C inverse. From paid pairs learn a correction to C. Reuse it only after the validation rule below.
2. Expose rows 512–1535. Select 256 by expected influence on the other rows. Use the updated inverse on those 256, pay for the answers, and revise the entire model again. Fix the selection before receiving any second-wave answer. No changes to C outside its FP32 cell.
3. Freeze the second update before admitting rows 1536–2559 to the solver. Return the 768 remaining pool rows and 1,024 new rows with the final model. The latter are the common terminal holdout. Neither the replies nor success flags here enter learning.

The controller supplies the actual parameter corrections, chosen rows and executable proposals. The experimenter supplies the procedure, gradients, features, solver, update test, timing and service. This tests a dependency between experiments, with no claim that the procedure invented itself.

## From a reply to a weight edit

On C's forward path from q, keep the eight scalar sites nearest a half-integer per row (first in time then column on ties). Compute the derivative of their pre-round ticks with the incoming half held fixed, using native autograd. Orient each gradient toward the nearest threshold, scale each parameter by 0.49 of the smaller adjacent FP32 spacing divided by √3, and normalize the resulting vector to unit length g. Let t be the half-integer distance divided by that pre-normalization length. Drop zero derivatives and t > 2.5. This is a local approximation. The true map still decides all releases.

If C(q) agrees with A(q), mark those sites as noncrossing. Otherwise compare C's forward state just after each site with C's inverse trace from A(q) at that same cut. A plausible single crossing requires a signed one-tick change in precisely that updated coordinate and nowhere else. Mark the smallest t such site as crossing, ignoring other sites on that row. Skip a mismatch with no plausible crossing. These labels are hypotheses. Include successes as well as failures. Use q from the actual paid question. For acquisition use q from C's inverse of X, without any paid labels.

In normalized coordinates m estimate the shared residual by minimizing half the squared norm plus the sum of negative log normal CDFs at y(g·m−t)/0.25, y positive for crossing and negative otherwise. Use L-BFGS-B from zero, at most 20 iterations, bounds ±√3. Ridge controls instead fit g·m by the conditional normal mean on the indicated side of t, with unit ridge and clipping. Round each edit to the packet precision before use. A zero packet recovers C. Only the nonconstant parameter tensors move.

For each update fit the union of all earlier paid observations and the first three quarters of the current wave. The last quarter of this wave in dispatch order is validation. Compare how often the old and trial model reproduce the paid **replies** exactly from the proposals. Require a strict increase, otherwise retain the earlier model. On acceptance, refit with the complete wave and preceding waves. Record dissent and rollbacks. At most four fits per sender per strategy. A veto leaves the measured pairs available.

## How the next experiment is chosen

At each open site let p be the normal CDF of g·m−t and v = p(1−p). Score each pool row by summing vᵢ vⱼ (gᵢ·gⱼ)² across its sites i and all sites j on **other** pool rows. Select the 256 highest scores with earlier index on ties. This estimates how much observing one threshold could change other decisions. Check the exclusion of self terms against direct sums. The selected, ranked order determines validation as well.

Compare to C throughout, freezing the first edit, blind acquisition with m=0 in the ranking only, largest and smallest summed v, first 256 in index order, identical active selection but proposing C in wave two, pooled ridge with active and fixed order, always applying refits without validation, discarding all positive labels, and permuting labels within each fit in sorted groups of 32 by t (cyclic shift by half the group, unchanged singletons). All other machinery identical. Removal, permutation and ridge apply in both waves. Frozen uses the same wave-two schedule and questions as the candidate. A permanently canonical policy simply uses sequential order.

## Hard decision

Apply [the registered plan](../../../../_research/gates/compass-counterfactual/096.plan.json). Per family, independently require ≥16 additional terminal returns over C, ≥8 over the frozen first correction, and at least two terminal rows recovered by the candidate and missed by all of C, frozen, blind selection and canonical second questions. For such a row require both updates accepted in that capture, a changed second-wave membership versus blind selection, and a noncanonical second-wave question. Compare the net competitive effect on **all** 10,240 returns, charging every calibration attempt. Require ≥16 over the best other arm and ≥8 over causal controls. Report first correction gains, vetoes, head-to-head wins and losses and per-capture effects even if the terminal or competitive test fails. These comparisons are finite, with no proof of identifying the original weights, no automatic promotion and no local tuning after failure.
