# Halite · silence can make a new experiment possible

FRAME: readout
OFF-FRAME: uncalibrated transient weight edits on isolated NativeEigenCore CPU instances
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_halite.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, certify necessary rounds of safe learning over all initial interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated absolute detector on fresh Gaussian inputs with a known gain ceiling

Research-Gate: diagnostic native transfer and post-score bounds for compass-counterfactual/075. STOP_LOCAL_TUNING.

[Preregistered protocol](HALITE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/075.plan.json) · [Law](halite.holo) · [Commands](halite_decisions.json) · [Native counterexamples](halite_test.json) · [Scores](halite_pairs.json)

**Eight of twelve fresh models required at least three rounds of new evidence under the blind exposure contract. Four required four.** This bound applies to any controller guaranteeing the requested power, even with arbitrarily many parallel probes. All twelve Compass writes achieved over 99% of optimal power. A simple reference strategy also did so and used 118 fewer measurements.

The important difference from [Parallax](parallax.md) is the missing scale. There, the original archive gave the total gain, so small measurements could discriminate every remaining response in one batch. Here the voltage needed to detect a weak response can exceed the legal limit on another indistinguishable system. A silent reading excludes the dangerous system. It certifies permission to try a stronger edit.

## What the controller actually learned

An isolated NativeEigenCore supplies the change in one terminal channel, observed through a simulated three-bit power meter. No precalibration, model labels, gradients, hidden states, original outputs or exact powers enter the controller. The earlier [Opal](opal.md) polynomial was recompiled from 3,625 older trials. Given two edits with uncertain gain and relative phase, the [controller](halite.py) used this polynomial to imagine measurements and score their expected contribution to a coherent write. It chose experiments, pruned incompatible predictions, selected a mixture and used the resulting edit as a component of another experiment. It made 132 such combinations. All 120 intermediate combinations were measured again before reuse.

I supplied the range adjustment, gain ceiling, triangular exposure bound, pair order, sample grid, proposal language, eigenvector optimizer and stopping conditions. Opal supplied the fitted surface. The learner selected the probes and coefficients from the observed bins. Every command and write was reproducible by replacing the fitted surface with direct arithmetic. The round bound establishes an information requirement. It gives no autonomous invention credit for the supplied procedure.

## Cost and causal evidence

| Method | Concat reads | Born reads | Mean power relative to optimum | Successful writes |
|---|---:|---:|---:|---:|
| Compass | 497 | 598 | 99.65% | 12/12 |
| Common reference, two angles | 437 | 540 | 99.52% | 12/12 |
| Common reference, three angles | 503 | 606 | 99.69% | 12/12 |
| Recursive, three angles | 563 | 666 | 99.71% | 12/12 |

The score credited 513 less read count per successful write. Against the best baseline the margins were −60 Concat and −58 Born. The minimum was +6 per family. The intervention count passed at three and five, with zero replay disagreements. The full gate failed.

The 713 initial readings were identical for Compass and the two-angle reference. The learner needed 262 mixture measurements against 264. Recalibrating promoted edits added 120. **Even making every recalibration free would leave gains of zero and two**, both below six, holding the rest of the acquisitions fixed. Local tuning of recalibration cannot close this gap.

The [auditor](audit_halite.py) restored all temporary edits and built 41 counterexamples by rescaling actual value weights and compensating the merge. On Born this requires conjugating the value factor across both heads. On each example it removed one silent answer while retaining every preceding measurement. A compatible model gave about two threshold units on the deleted trial and nearly sixteen on the next one. The cap was eight. These witnesses concern the first coordinate's calibration path. A separate construction exchanged and conjugated adjacent coefficients with opposite signs to give a response orthogonal to the original with equal power. The largest normalized absolute overlap after executing the alternative on the model was below \(2.61\times10^{-16}\). No unit write can deliver 96% on both orthogonal rows since their normalized powers sum to at most one.

## Why every strategy needs feedback

Write \(h\) for the unknown complex response row, \(G=\|h\|^2\), \(B=4\) for its public upper bound and \(T=2^{-66}\) for the first detectable power. A diagnostic command \(w\) has norm at most one and must guarantee \(|hw|^2\le8T\) on all rows consistent with prior answers. The final write is graded separately. The model class admits every row with nonzero entries inside the gain ceiling. Independent nonzero scaling of each value component and reciprocal change of its output mixing coefficients realize the class on these inputs.

Suppose every row of gain below \(U\) is still possible. Aligning a row with the proposed command, or approaching that alignment when some components vanish, forces \(U\|w\|^2\le8T\). Thus every row of gain strictly below \(U/8\) gives zero on **every** legal probe, including a whole parallel batch. Repeat after the zeros. If \(G<B/8^k\), after k rounds the true row and its orthogonal alternative still agree on the whole available transcript. A correct write cannot be guaranteed. This is the preregistered lower bound.

**Matching upper bound, derived after scoring.** In the ideal noiseless model, take a finite net of unit directions so that some direction captures at least 0.999 of the power of every row. Such a net exists by compactness of the finite-dimensional sphere. Starting at \(U=B\), test every direction in parallel at power levels \(L=(U/8)1.01^j\), for \(0\le j\le210\), using amplitude \(\sqrt{T/L}\). Commands satisfy both limits through the rounds used here. A hit means unit-direction power at least L. If any hit occurs, the highest firing level supplies at least \(0.999/1.01\) of the optimum because the grid extends beyond U. Otherwise replace U by \(U/(8\cdot0.999)\). On all twelve archived gains a hit is guaranteed by the lower-bound round. The net is an existence proof and was never executed.

| Seed | Ideal rounds required | Compass schedule | Two-angle schedule | Call lower bound for a uniform guarantee at the ideal round |
|---|---:|---:|---:|---:|
| Concat 77100 | 2 | 12 | 5 | 5 |
| 77101 | 3 | 14 | 7 | 3 |
| 77102 | 3 | 13 | 6 | 5 |
| 77103 | 1 | 15 | 5 | 836 |
| 77104 | 2 | 16 | 6 | 74,612,670 |
| 77105 | 3 | 17 | 7 | 32 |
| Born 77200 | 3 | 16 | 9 | 63 |
| 77201 | 4 | 15 | 8 | 66,917 |
| 77202 | 4 | 16 | 9 | 22,535,694,238,917 |
| 77203 | 2 | 17 | 7 | 2,759 |
| 77204 | 4 | 19 | 9 | 12 |
| 77205 | 4 | 18 | 8 | 35 |

Schedules count batches under a straightforward regrouping of the recorded serial calls. Independent axis searches run in parallel, followed by independent pairs at each tree level. All star probes can run in a single final batch. The last column bounds the cost of a guarantee across **all orientations at the recorded gain**, with safety still required over the full blind class. It does not price the single observed input. Counts of two to sixty-three can be very loose.

## Why parallelism alone is expensive

This second, post-score bound explains the last column. Consider the all-zero branch of any deterministic r-round policy, and average uniformly over directions in complex edit width d at fixed G. If the first hit happens by round r, one command on that predetermined branch must have squared alignment at least \(s=B/(8^rG)\). The fraction of unit directions with squared alignment above s is \((1-s)^{d-1}\). To see this, normalize d independent circular Gaussians. Their independent squared lengths are exponential after common scaling. Condition on the sum of the last d−1 lengths and integrate the first exponential tail. Each remaining integral contributes \(1-s\).

For N calls, use a union bound over the first-hit opportunities. A fixed final write after all zeros covers at most \(0.04^{d-1}\) of the orientations. Hence a guarantee requires

\[
 N \ge \left\lceil \frac{1-0.04^{d-1}}{(1-B/(8^rG))^{d-1}}\right\rceil
\]

when \(0<s<1\). Five rows exceed the 512-call ceiling at their ideal round even after increasing their recorded gains by one part per million. For Born 77202 this leaves a bound above 22 trillion calls. One extra round reduces the same lower bound to three calls. That latter number alone says nothing about sufficiency.

The next research question is whether a learner can infer which directions still need exposure and spend a round only where evidence is scarce. A useful comparison must charge both the batches and the total calls. Changing the threshold, normalizing by the hidden gain or allowing an unmetered analog channel changes the problem.

## Verification boundary

Plan 64a8c4d16, implementation aba246bee, measured records af27a6e7d. The independent replay reproduced all four artifacts byte for byte. All 4,410 diagnostic calls across the four arms stayed below eight threshold units, with maximum below 7.985. The largest discrepancy between native and reconstructed powers was below \(5.67\times10^{-7}\) bin units. Acquisition used 4,422 native passes and the audit used 1,093 more. Main routine CPU / elapsed seconds were 11.008 / 11.097 for acquisition and 10.852 / 10.913 for replay. Peak RSS was 405,476 and 406,940 KiB. Imports and post-score checks are separate.

[FormalGen and Lean](Halite.lean) check rational threshold arithmetic, the induction conditional on the open-ball support bound, orthogonal incompatibility given the sum bound, and the net and grid inequalities. The continuous realization, compactness and spherical-measure arguments are mathematical derivations here. The [checker](halite_proof.py) verifies the archived gains with exact rational arithmetic on the recorded floating values. The detector, operating limits and Gaussian inputs are research assumptions. No production weights were changed.

Run the header command beside this file, then substitute `halite_proof.py` for `audit_halite.py check`.
