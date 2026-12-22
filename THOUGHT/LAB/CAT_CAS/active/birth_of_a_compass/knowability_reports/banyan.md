# Banyan · a certificate of failure generates the next experiment

FRAME: readout
OFF-FRAME: cached key interventions on isolated Eigen Buddy attention modules
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error banyan_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile an obstruction into a new experiment and bound necessary adaptive depth
BRANCH_STATUS: OPEN
OFF_MOONSHOT: operator theory and finite projection checks only, no language or hardware claim

Research-Gate: diagnostic preregistered construction and lower bound after compass-counterfactual/081. No optimization claim. The Sorrel stop stands.

[Preregistration](BANYAN_THEORY.md) · [Learner](banyan.py) · [Acquisition and replay](audit_banyan.py) · [Instrument](banyan.holo) · [Exact checks](banyan_exact.json) · [Native records](banyan_native.jsonl) · [Checker](banyan_proof.py) · [Lean](Banyan.lean)

**One question does two jobs.** It certifies why every available edit fails, then requests a direction outside the span of all those edits. The measured result determines the next such question. On an explicit class this loop needs arbitrarily many adaptive rounds, even against a controller that can ask arbitrary mixtures and keep every answer.

The method reached all 28 exact targets and all 12 native projection targets. At depth nine it took ten rounds without knowing when the chain ended. A direct projection algorithm also attains the bound. This is a result about necessary experimental access. The number of independently invented learning rules in those ten rounds is zero.

## What was supplied and what was learned

A pull of v returns the edit vector Aᵀv. A push of x returns its measured effects Ax. Commands are real linear combinations of the edit vectors obtained so far. A is hidden. Score dimension is d and edit dimension is 2d. The final edit has unit norm. We first solve for a specified equal effect b, then normalize. Linear rescaling permits unit probes.

From the [Sorrel archive](sorrel_calls.jsonl) the learner crossed all six live pulls with all six pushes per installation, giving 2,304 pairs. Within each space it tried ten cyclic or reversed contractions and a product of sums. Testing 242 signed equalities between the two spaces left one

    v · (Ax) = (Aᵀv) · x.

The first installation already resolved this limited grammar. Mismatching pushes with edits left zero candidates. Reindexing scores by one position selected the inverse shift. The code assumes the edit-side contraction is ordinary pairing when deploying this rule. It cannot automatically handle an arbitrary unknown change of coordinates. Replaying the earlier [Vernier](vernier.md) measurements through [Thimble](thimble.md) rebuilt the stored elimination rule. The joined instrument was sealed before the transfer checks.

I supplied the equality grammar, the goal of obtaining an independent edit, the normalization, the allowed question span, the projection and stopping logic. The learner identified the relation, reused an earlier synthesized operation to calculate the coefficients, and chose the actual experiment and stopping time from the observed effects. No axis list or stopping depth reaches it. Removing the stored programs with all prior evidence retained permits recompilation. Direct arithmetic bypasses induction. This work does not demonstrate that Compass independently selected the objective or invented the recursion.

## Why the question works on any surjective linear map

Let X be the edits already executed and Y their measured effects, as columns. Write S for the span of Y. If b is in S, apply to X the same coefficients that yield b from Y. Otherwise set

    h = b − projection of b onto S
    p = h / (b · h).

Here b · h = ||h||² > 0. The question p annihilates every old effect and pairs to one with the target. Hence no old edit could have achieved the target. This is the unique question with those pairings in span(b,Y). The program uses the fitted contraction to express the constraints and the inherited elimination instruction to solve the resulting Gram system.

Pull p. By the recovered identity w=Aᵀp is orthogonal to all old edits. For full row rank it is nonzero. Push w. Since p · Aw = ||w||² > 0, this effect is outside S. The dimension grows at every failure. At most d pairs suffice. Every edit lies in the row space of A, so the solution is orthogonal to the kernel and therefore minimum norm. Normalizing gives equal positive scores. The best minimum need not be attained by equal scores on a general map. For example the rows (1,0) and (2,1) admit minimum one with (1,0), whereas equality requires x₂=−x₁ and limits the minimum to 1/√2.

A theoretical extension gives an exact stopping test for a singular map. If w vanishes, p annihilates the entire attainable image while still pairing to one with b. Further questions cannot achieve b through this operator. This distinguishes a missing direction in memory from a missing direction in the device. The numerical runner assumes surjectivity and does not implement a noise-robust version of this diagnosis.

## A class that forces repeated feedback

Choose b=u₀, the positive unit constant vector. Let u₀,...,uᵣ be orthonormal in d dimensions. Write c=2d. Let R have d orthonormal rows and 2d columns. Define

    A = B R
    B = I − (1−1/c) u₀ u₀ᵀ − Σ_{i=0}^{r−1} uᵢ₊₁ uᵢᵀ.

Thus Bu₀ = u₀/c − u₁ if there is a successor. Every other axis maps to itself minus its successor, with no subtraction at the end. On the orthogonal complement B is identity. This family is a constructed set of possible attention projections. With invertible complex query blocks Q per head any real block [L M] is realizable by solving conj(Q) K = (L − iM)/scale. Random initialization is a different claim.

B is invertible. Its norm is at most two by separating the diagonal scaling and partial shift. Its inverse sends u₀ to c times the sum of all chain axes, and sends uⱼ for j>0 to the sum starting at j. The squared Frobenius norm of the inverse is c²(r+1)+r(r+1)/2+d−r−1. Thus the conditioning cost is polynomial. The available margin still shrinks with depth and dimension.

For j=0,...,r define the positive certificate

    pⱼ = u₀ + (u₁+...+uⱼ)/c.

The perturbation norm is √j/c < 1/(2√d), so every entry is positive. The key cancellation is

    Bᵀ pⱼ = uⱼ/c.

After the first j axis edits, pⱼ lies in the span of b and their outputs, is orthogonal to all of those outputs and pairs to one with b. It is exactly the question constructed by the learner. Its pull is Rᵀuⱼ/c. Until this pull, no old command can make every score strictly positive, because its effects pair to zero with a strictly positive vector. The next push exposes the successor, or closes the equalization if there is none.

The edit giving b is x*=c RᵀΣuⱼ. Its norm is c√(r+1). It is also Aᵀ times the strictly positive vector c²Σpⱼ. Thus every edit whose effects dominate b must have inner product at least ||x*||² with x*, and cannot be shorter. The optimum unit minimum is exactly

    1 / (c √(d(r+1))).

A rival can start at b and alternately remove old directions from each pull and push result. The resulting nonzero response residuals point along the successive axes up to sign. This direct rival reconstructs the axes in the exact checks. The law is reusable, with no exclusive algorithmic advantage.

## Why another controller cannot skip the rounds

This argument quantifies over deterministic policies, including nonlinear computation and unrestricted memory. It is a worst-case statement. The completed map can depend on the policy. Assume d≥3r+3. A group consists of one or more successive pulls and the pushes that follow before the next pull. Allow adaptation inside the group. Initial pushes can only use zero. Disregard a last group of pulls with no push for the moment.

Fix R. Start with just u₀. For the next group answer every pull using the map ending at the current axis uⱼ. Just before the first push choose uⱼ₊₁ perpendicular to all axes chosen so far and **every pull question so far**, then append the link. In a transcript of at most 2r+1 calls, at most r+1 axes and 2r+1 questions need to be avoided at any such choice up to the extra link. Their span is proper. Even if the questions depended on all earlier answers, they are fixed by then.

An appended link changes a pull by −Rᵀuⱼ times the question's component along uⱼ₊₁. This vanishes for every old question. It changes a push by −uⱼ₊₁ times the edit's component along Rᵀuⱼ. Before the group that first uses this link, every previously pushed edit lacked that component. Indeed uⱼ was chosen perpendicular to all questions in those earlier groups, and their pull answers had no uⱼ component in R coordinates. The first group has no earlier nonzero edit. Answer the group's pushes using the extended map. All later choices preserve these answers. Any unused suffix can be filled in the same orthogonal complement. This constructs one fixed map consistent with the whole transcript.

- **Known depth.** With at most 2r calls, there are at most r groups with both kinds of call. If exactly r, all calls are spent. Otherwise even counting a final group of pulls alone there are at most r pull groups. Complete the remaining axes through uᵣ, avoiding all questions. Every returned edit lacks the Rᵀuᵣ component. Thus pᵣ rules out even strictly positive scores. For r=0 without a pull there is no edit. Conversely, given r, the last push can be omitted. The final pull already supplies the last axis and their scaled sum gives the optimum. The exact bound is **2r+1**.
- **Hidden end.** Require correctness also when there is one more link. Within 2r+1 calls there can be at most r groups containing a push after a pull. After those groups any last pulls can be answered under a length-r map without opening a new link. Complete the length-r axes if necessary, then pick uᵣ₊₁ perpendicular to all the questions and old axes. The two completions agree even on these last pulls. No past push used the final Rᵀuᵣ component, and no available command has a component along Rᵀuᵣ₊₁. On the longer map pᵣ₊₁ rules out success. A policy correct on both therefore needs **at least 2r+2 on some length-r input**. The controller attains that bound without the depth. It verifies closure by pushing the last edit.

A free coordinate actuator breaks the feedback conclusion. All columns can be read in one parallel batch. Disclosing the frame removes the need to learn its successor directions. The theorem allows neither side channel. It makes no lower-bound claim for ordinary random projections, probabilistic success or noisy hardware.

## Checks and limits

The [protocol](BANYAN_THEORY.md) was committed at `aa879b6b1`, the controller at `d36e8b864`, and the learned law at `e83031955`. No new optimization round ran. The exact rival matches the theoretical call bound, so this was a construction and falsification study.

| Evidence | Cases | What was checked |
|---|---:|---|
| Rational frames at d=9,16,25,36 | 28 | All prescribed depths through 11, 135 pairs, exact questions, positive certificates, longer continuation, rival and free actuator |
| Concat and V2 with changed K | 10 | Depths 0,1,3,6,9 on each, exactly 1,2,4,7,10 pairs, table-free stopping |
| Original concat and V2 weights | 2 | Both needed 32 pairs to equalize all 32 scores with this controller |

Across the changed projections, worst relative margin error was below 2.4 × 10⁻¹¹ and the installed operators agreed within 2.6 × 10⁻¹⁵ relative. Across all native runs the equalization residual was below 1.5 × 10⁻¹¹ and relative command distance from direct least squares below 6.6 × 10⁻¹². On original concat the maximum relative difference between the floating Gram question and direct least-squares projection was **0.0006253**, despite accurate final equalization. Two-pass reorthogonalization is supplied in numerical mode. The general proof uses exact arithmetic. Two unmodified cases do not establish typical behavior.

There were 224 native controller calls and 750 audit calls per pass. The two changed-weight banks reuse the same installed query frames at different depths. The archive, inherited programs and their earlier collection costs remain prerequisites. No claim of training savings. CPU time inside the test was 2.95 seconds and replay including induction was 4.35 seconds. Both native models were restored after each intervention. The stored commands were recompiled from answers and the outputs independently reproduced byte for byte.

Use REPRO above to check the closed record and [eight Lean lemmas](Banyan.lean) through FormalGen. A mutated cost conclusion is rejected. The kernel checks finite telescoping, positivity, a scalar inconsistency, dimension and cost arithmetic, and scalar transport and preservation implications. The adaptive adversary, vector-space existence, optimality and numerical results are separate mathematical and executable checks. For full verification substitute `audit_banyan.py check` with the same environment.

**Remaining boundary.** The controller discovered a relation and used it to instantiate a supplied strategy. An independent strategy can reach the same bound. The next invention claim has to concern discovering or revising the strategy itself. A long compulsory sequence of measurements cannot establish that by itself.
