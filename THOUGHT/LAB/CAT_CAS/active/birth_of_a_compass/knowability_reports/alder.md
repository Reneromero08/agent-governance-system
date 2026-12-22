# Alder · six orders of access, one predictable plan

FRAME: readout
OFF-FRAME: isolated Eigen Buddy low rank phase adapters with controlled input columns
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error alder_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, distinguish access from scheduling and derive the entire observable space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic training on software copies, no model deployment or quality claim

Research-Gate: diagnostic theorem and falsification checks after compass-counterfactual/082. No optimization, new empirical score, or competitive promotion. The [Linden stop](linden.md) stands.

**A mixture of training examples exposed a distinction that unlimited smaller mixtures could never expose.** The widest constructed adapter had 64 hidden units. Its measured space grew through dimensions 7, 22, 42, 57, 63 and 64 as the number of sources allowed to interact in one update rose from one to six. Yet all 317 questions across the 12 installations were predictable from initial calibrations alone. The learning rule proposed working experiments. Their later answers were necessary to reconstruct the target and unnecessary for planning the next experiment.

[Protocol](ALDER_THEORY.md) · [Learner](alder.py) · [Native replay](audit_alder.py) · [Sealed rule](alder.holo) · [Calls](alder_calls.jsonl) · [Results](alder_test.json) · [Checker](alder_proof.py) · [Scalar proofs](Alder.lean)

## What actually learned

The experiment uses the [Eigen Buddy adapter](../../../../EIGEN_HOLO/eigen_buddy/training/auto_feedback.py#L23) on isolated CPU copies. Its output matrix starts at zero. Before training, any input returns zero for every possible hidden layer. We choose the adapter's input columns for a controlled system identification experiment. There is no trained Qwen model here.

I supplied the reset and update protocol, the ability to add weighted losses, a rational formula family, the rule to search for a new direction and a public calibration channel per hidden unit. Compass saw three development readings on 16 units. It used the inherited [Thimble](thimble.md) elimination program in [Banyan](banyan.md) to infer how two measured effects combine. The learned coefficients round to

    join(x,y) = (x+y−2xy)/(1−xy).

The largest coefficient deviation was below 3 × 10⁻¹². The residual of the equation with denominator cleared was 3.18 × 10⁻¹⁴ against 0.0537 on a cyclic mismatch. The unrounded law was sealed before transfer. It scored sums of previous commands, including self-pairs, by the norm outside the paid span. The learner chose the commands and their parents. No schedule of orders was provided.

There are three distinct findings.

1. **Access.** A maximum of j sources in a reset experiment gives an exactly characterizable space. At 24 strict increases above one, actual learned commands separated alternative probe assignments invisible to all smaller experiments. We constructed these pairs *after* acquisition from the recorded directions. They certify the ability of the selected queries to separate possible worlds. The live learner never saw those pairs.
2. **Invention.** Replacing the learned law by addition stalled after 42 singleton commands in total. Ordinary SGD on the same 317 commands stayed at the source rank. The AdamW law and the mixture actuator both matter. The authorization to mix was present from the start. Recompiling the law from the raw development answers succeeded. Deleting the file while preserving that evidence costs no new measurement.
3. **Feedback and competition.** A controller with only the measured singleton calibrations simulated every later calibration and picked exactly the same 317 commands. It then acquired their actual target responses. The analytic law made the identical choices. Even a fixed dense design recovered every target in the same number of transfer calls. No autonomous sequence of new learning rules or competitive advantage follows.

## Why this happens

Write X for the k × n positive matrix of preactivations of the n source examples. Each example is a coordinate input. Let H = GELU(X) entrywise, w the nonnegative weights, and z = H w. Use a summed squared loss to target one, scaled by ε/2, where ε is the optimizer stabilizer. Since the up matrix is zero the down gradient vanishes. Its only change is AdamW decay by c = 1 − 0.001 × 0.01. The up gradient is −ε z. On the first bias-corrected update the normalized up vector becomes

    v(w) = z / (1+z).

The public k calibration examples have identity preactivations, giving this vector after dividing by the learning rate and GELU(c). The held-out coordinate has unknown preactivations p. Its normalized answer is v(w)ᵀu, where u = GELU(cp). The calibration is independent of u. Substitution gives the join formula. Plain SGD, rescaled for the same loss, produces z itself, so all mixtures stay in the span of the single columns. The optimizer's nonlinear normalization makes these interactions measurable.

### Exact scope theorem

For fixed positive source columns and resets, the span of measurements obtainable using at most j distinct sources is exactly the sum of all spaces of functions on the hidden rows depending on at most j source coordinates. Here j ≥ 1. Equal rows on a chosen subset yield equal responses, which proves inclusion in one direction.

Conversely fix a nonempty subset I and partition the hidden rows by equality on I. Choose a positive vector on I whose dot products with the distinct projected activation rows are all distinct. Only finitely many hyperplanes are excluded. Write the resulting positive values as d₁,…,dₘ. Vary the common intensity t > 0. A relation between the m functions t dᵢ / (1+t dᵢ) vanishing for every t becomes a polynomial identity after clearing denominators. Evaluating it at −1/dᵢ leaves only coefficient i times a nonzero factor. Hence all coefficients vanish. These measurements span every class indicator. Equalities of H and X coincide here because GELU is strictly increasing on the positive axis.

It follows that **every** adaptive transcript agrees on two possible probes exactly when all sums of u within those classes agree. Reuse every old measurement or recompute any statistic of them. The next allowed reading still agrees by induction. On the other hand, even one generic source with k distinct positive values suffices in exact arithmetic if arbitrary intensities are available. Severe numerical conditioning can hide that fact. Our two unstructured controls have full scope-one dimension.

### Width bound, including an equality construction

Suppose a pair first becomes distinguishable at scope r ≥ 2. Choose r columns where their projected difference is nonzero. Aggregate u−u′ over identical projected rows. The resulting signed table has every proper marginal zero. It must have at least 2^r nonzero cells. For one axis a nonzero vector summing to zero needs two entries. Slice a higher-dimensional table on the last axis. At least two slices are nonzero because they sum pointwise to zero. Each nonzero slice has all its own proper marginals zero. Induction doubles the required support. Each occupied cell needs a hidden unit.

Equality is attained by taking two distinct positive levels on each of r axes and one unit per combination. Exchange two positive probe values between the alternating classes. Dropping any coordinate balances the two assignments. Scope r separates by the theorem. For any positive weights using all r columns, the alternating response is a mixed finite difference of s/(1+s). Its r-th derivative has constant nonzero sign (−1)^(r+1) r!/(1+s)^(r+1). Integrate it over the product of the positive increments. Thus every such full mixture separates this pair. The two-level populations are tightness witnesses. The learner handles the same raw adapter outputs on multilevel, incomplete and unstructured populations.

### What if training can continue?

This is a further mathematical check, outside the one-step trial. Limit the **union** of sources used since reset to j, permit any number of AdamW steps, leave the held-out column untrained, and observe the same readouts. Now the complete invariant for positive tags p is their multiset within each projected row class. If these multisets agree, a permutation within each class matches the tag assignments. Training on those sources preserves the symmetry of equal rows because the optimizer starts with zero moments and acts coordinatewise. Calibration columns are untouched except for decay. At any step the tag column has decayed by the same scalar on all rows. The full transcript agrees.

For necessity take t−1 optimizer steps with a connected zero loss and actual zero gradients, so moments remain zero and decay still runs. Then apply one positive update. Bias corrections change the common constants, giving the same rational separation argument on the decayed source levels. For each projected class this recovers the sum of GELU(c^t p) for every t ≥ 1. Equality on a sequence accumulating at zero forces equality of the power series in the scale. GELU(x) = x Φ(x) contains every positive even power with nonzero coefficient, from integrating the exponential series. Hence all even power sums agree. For finite positive multisets this identifies all values and multiplicities by polynomial interpolation on the union of the squared supports. The alternating two-value construction survives this stronger observer. Matching a single sum alone need not.

If instead the limit resets **each step** while the optimizer persists, two singleton steps can already defeat the two-source witness. To see it, first take source levels zero and positive, then use continuity to move the zero slightly above zero. On the first visit to each source, its column has only decayed before use. Scale the respective weighted losses to produce gradient magnitudes 0 or ε in each hidden row. At step two this is possible because the scalar prediction is common to the two assignments and below one for sufficiently small source activations. For normalized gradient magnitudes a,b in {0,1}, the new contribution is

    (β₁ a+b) / [(1+β₁)(1+sqrt((β₂ a²+b²)/(1+β₂)))].

The value at (1,1) is 1/2 and the sum at (1,0) and (0,1) exceeds 1/2 for positive β₂. The decayed first contribution cancels. Thus a joint contrast appears even though neither step mixed sources. This distinguishes the budget per update from the sources jointly retained in optimizer state.

### Check before proposing another feedback claim

Any calibrated problem where each query returns a **known linear functional of an unrestricted unknown vector** has this obstruction for exact recovery. On any adaptive path with fewer than k scalar target readings, perturb an interior target along a common nonzero null direction. All decisions still agree. Conversely k independent functionals suffice if the span is full. When all response vectors can be simulated from public calibration, select that basis before seeing a single target answer. No choice of planner can establish a worst-case adaptive saving in target calls under those assumptions.

This extends to previous observations. If they span rank s, use k−s more independent questions to complete the basis. Here each of the 12 live schedules is a basis, so deleting any one target reading leaves two possible target vectors even with all the other readings, the whole program and unlimited recompilation. That proves necessity for recovering the vector. It says nothing about necessity for *choosing* the next experiment. The next frontier needs a decision where different answers change which interventions are feasible or useful, with a lower bound against precomputing the whole plan.

## Receipts and costs

| Seed | Universal dimensions by maximum sources | Higher orders witnessed |
|---|---|---:|
| 89202 | 3, 4 | 1 |
| 89203 | 4, 7, 8 | 2 |
| 89204 | 5, 11, 15, 16 | 3 |
| 89205 | 6, 16, 26, 31, 32 | 4 |
| 89206 | 7, 22, 42, 57, 63, 64 | 5 |
| 89300 | 5, 9 | 1 |
| 89301 | 8, 24, 36 | 2 |
| 89302 | 8, 25, 42, 48 | 3 |
| 89400 | 7, 17 | 1 |
| 89401 | 10, 33, 35 | 2 |
| 89500 | 16 | 0 |
| 89501 | 32 | 0 |

Each full arm used 317 transfer updates and 12,248 scalar readings counting calibration. The three development calls cost another 51 scalars. The addition control used 42 updates and 1,332 scalars. Offline paired checks used 24 further updates with two held-out columns per check. The largest relative reconstruction error was 1.82 × 10⁻¹² for live, source formula and planned in advance, and 6.59 × 10⁻⁸ for fixed dense. All met 10⁻⁵. The largest observed mixture prediction error was below 2.24 × 10⁻¹¹. These are deterministic checks on the stated cases only. Full replay used 1.86 CPU seconds in the script body, excluding imports, with 398,916 KiB peak resident memory.

The native paired readings differed by at least 0.08236 in normalized units. Largest lower-marginal discrepancy was below 3.47 × 10⁻¹³. Finite near-equality cannot rule out unlimited precision. An independent certificate therefore computes exact rational nullspaces of every old indicator matrix, finds a contrast of maximum norm one and places the new probe activations at 3/4 ± a quarter of that contrast. These are feasible by monotonicity. For each selected command the resulting **exact** pair has a certified normalized gap above 0.05191. The certificate can use a different pair from the float replay.

The checker bounds GELU at the exact binary source values using alternating integrated exponential terms and the arctangent identity π = 16 atan(1/5) − 4 atan(1/239), then encloses all recorded live response coordinates within 10⁻¹³. A numerical approximate inverse is rounded to a rational grid and the residual is bounded with integer arithmetic including the enclosure and grid errors. Every infinity norm bound is below 2.23 × 10⁻⁸, hence all 12 ideal schedules are invertible. FormalGen verified [seven Lean lemmas](Alder.lean) and rejected a statement mutation. They cover scalar algebra and one counting step. The general span theorem, repeated-update argument and induction are hand proofs.

**Audit correction.** Protocol commit `99ad4b0e6`, source `1ceaa9a44`, learned rule `fa8600082`. All 12 histories were sealed before the original grader attempted to multiply by the source matrix in the wrong orientation. In `67cf369db` I transposed it for that check and added a grade-only path pinned to the existing transcript. No replacement draws, thresholds or planner changes. The single full replay regenerated the development file, every call and the graded record byte for byte. Run REPRO here for the certificate and substitute `audit_alder.py check` for `alder_proof.py` for that replay.
