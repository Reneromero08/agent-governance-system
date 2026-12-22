# Kestrel · three readings make a group test reliable

FRAME: readout
OFF-FRAME: sparse phase changes in isolated Eigen Buddy R3 models with a one-bit projection monitor
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_kestrel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover a measurement from an ambiguity and transport a later adapter
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated maintenance interface and compensated model copies, no production edits

Research-Gate: diagnostic native adapter transfer and post-score bounds for compass-counterfactual/078. STOP_LOCAL_TUNING.

[Protocol](KESTREL_TEST.md) · [Gate](../../../../_research/gates/compass-counterfactual/078.result.json) · [Learner](kestrel.py) · [Harness](audit_kestrel.py) · [Frozen choices](kestrel.holo) · [Test](kestrel_test.json) · [Scores](kestrel_pairs.json) · [Independent replay](kestrel_proof.py) · [Conditional algebra](Kestrel.lean)

**The Compass calibrated eight recipients before seeing the new weight patch. All eight patches transferred.** After three reference readings the learner could certify a group test using a single comparison. The same test was impossible to guarantee after only two reference bits. Fixed algorithms also solved every case, and the best ones used five fewer readings in total.

## What the old measurements could never reveal

[Direct substitution at the frozen output head](fulcrum.md) exposed its entire linear map. Upstream, [both R3 models](../../../../EIGEN_HOLO/eigen_buddy/benchmarks/frontier_r1_r2_r5/README.md) rotate a complex feature vector, then project its real and imaginary coordinates by P. Rotate the final [phase layer](../../../../EIGEN_HOLO/eigen_buddy/core/phase.py) by R and change the projection to P R⁻¹. The ordinary computation is still Pz. Every prompt and every old downstream substitution agrees in exact arithmetic. Across calibration and test positions the largest logit discrepancy on either rotated copy was 2.23×10⁻¹⁶ or less. The monitor never exposed these roundoff differences.

Yet a later donor patch D must be written as D R⁻¹ to transport it across the entire input space. Each model had a second installed frame with the same first bit and an opposite rotation on at least one channel. The transport operators are distance two apart, while allowed error was 0.001. Recompilation from the entire old function and the first bit cannot guarantee the right operator. This concerns transfer of an arbitrary patch, a stronger requirement than matching one particular finite set of outputs.

## What became possible after three bits

Each recipient has one common unknown phase θ. The reference follows it. A known number of other channels have independent additional angles δ between π/3 and 5π/3. The identities and angles are hidden. The one-bit monitor compares the pre-tanh change from a temporary projection edit against 10⁻⁷. Using the donor vector to set the units, a channel gives the real projection of a unit phasor. The test for a group subtracts one reference per member. Unchanged members contribute zero. A changed member contributes

\[
e^{i\theta}(e^{i\delta}-1)
=2\sin(\delta/2)e^{i(\theta+\delta/2+\pi/2)}.
\]

Each residual has length at least one. Its direction lies within π/3 of θ+π. The learner proposed directions from 289 possible residuals at each precision and ranked them by a guaranteed lower bound on the signed response. When it found a positive margin for every possible changed member, a single comparison could tell whether a group contained one or more exceptions. The code supplies the geometry for this bound. The learner selects the direction and tests its own certificate.

**Why two reference bits cannot guarantee this.** With θ fixed, the possible directions already span 2π/3. To make every permitted residual project strictly positively, the compatible values of θ must fit inside an arc of width less than π/3 around the chosen direction minus π. The four reply strings from two reference bits cannot cover the circle with such arcs. This lower bound applies to a universal single-direction test with all departures still possible, including a singleton query. It does not require connected posterior sets. It does not apply to a sequence of several tests or to prior measurements of the departures themselves.

**Why three suffice.** After three nearly equal splits of 3,158 cells, the residual uncertainty in the reference is at most 395 cells in width, plus endpoint padding. The half-width is below 0.126π. Even adding π/3 leaves an acute angle. Subtracting the reference from m channels and normalizing costs a factor √(m²+m), at most √992. The independently checked lower bound for the chosen direction after bit three exceeded 0.004 on every model. The monitor threshold was 0.0000001. This is the first certifiable precision, not a claim that every query requires three readings.

In the main run, calibration continued to final precision before applying group tests. Freezing the direction computed after three bits produced the same group decisions and final commands. This control still paid for later reference bits. Replacing the fitted direction by the negative estimated reference also reproduced every decision. It follows that the program can be recomputed and that fine reference precision is unnecessary for the group test alone.

**A bypass.** Try both signs of the real and imaginary axes. A sum of changed residuals cannot vanish here. Its projection opposite the unknown reference is at least 1/2 per changed member before normalization. One signed axis must detect it. This explains why the fixed-axis control succeeded and corrects the protocol's generic cancellation concern for this particular geometry. That control still measured the reference for the final write. Its group directions do not depend on that estimate.

## What happened to a later adapter

Four independent seeds per architecture, with one through four exceptions respectively. For each instance, after all choices were sealed, the grader generated one random rank-one change to the real projection. Each grade used the final input position in eight unseen sequences. The transport also had to satisfy the operator bound before any particular patch could count. Models were initialized locally and paired by construction. No accuracy on naturally trained models was tested.

| Method | ComplexVocabLM bits | V2 bits | Successful transfers |
|---|---:|---:|---:|
| Compass, composed groups | 201 | 198 | 8/8 |
| First certified direction retained | 201 | 198 | 8/8 |
| Analytical direction, same groups | 201 | 198 | 8/8 |
| Sorted prefixes | 200 | 198 | 8/8 |
| Reverse prefixes | 198 | 197 | 8/8 |
| Prefixes plus sampled subsets | 200 | 198 | 8/8 |
| Recursive halves | 197 | 204 | 8/8 |
| Fixed signed axes | 259 | 280 | 8/8 |
| Calibrate all channels separately | 1,536 | 1,536 | 8/8 |

The table shows variable angular codes where applicable. The score file includes the fixed and hybrid variants. Best family cost was 197 in both. The required gain was two bits per family. The Compass spent four extra bits on R3 and one extra on V2. The largest relative error of the transferred patch response was 0.001831 or less, below 0.01. The largest channel chord was below 0.000965. Both the first-bit-only knockout and cyclic reassignment failed on all eight.

For seed 82103 the learner started with 31,465 possible four-channel subsets and reached one in 16 group questions. It found channels 4, 5, 7 and 20. Across all cases it evaluated 3,975 candidate groups for 85 actual group tests. Of the chosen groups, 37 were neither descending prefixes nor singletons. The remaining 314 readings measured angles. The live total was 399 against 394 for the per-family winners. There were 10,782 charged readings across 19 arms, plus eight first-bit checks on countermodels. The cold compiler consumed the recorded bits with no live calls. Independent replay recalculated each reply, every support count on the live trajectories and the comparative scores. The complete replay reproduced all three artifacts byte for byte. Acquisition used 6.52 CPU seconds after imports, 6.61 elapsed, peak RSS 1,231,612 KiB. No persistent model edits.

## A feedback bound beyond the eight cases

Hold the relative shifts and support fixed and vary only the common angle. Even disclose the relative shifts and support. For the ideal one-bit **linear projection monitor**, the response of any fixed command is A cos θ + B sin θ. Its threshold changes the answer at most twice around a circle. A parallel batch of M positive-count commands therefore cuts the circle into at most 2M arcs up to isolated points. Each fixed transport estimate can cover at most 2 arcsin(0.001) radians by the reference channel alone. One way to see this is to intersect the unit circle with a disk of radius 0.001 about the estimated complex multiplier.

- **400 nonadaptive comparisons** cover less than 25.5% of a uniformly random common angle, even with arbitrary linear mixtures. The bound applies conditionally to each fixed random seed of a randomized algorithm.
- **Two feedback batches with 55 total comparisons** cannot guarantee success. If the first asks a questions, the second has at most 55−a on any branch. The number of positive-length pieces is at most (2a+1)(2(55−a)+1) ≤ 3,136. Multiplying by 0.002001 radians is still below 2π.

These are post-score mathematical bounds for an exact continuous sensor, without a rounding side channel. They concern uniform coverage or a guarantee. They give no lower bound on how many questions one lucky trajectory needs. [Lean](Kestrel.lean) verifies the conditional arc arithmetic and two-batch product bound. The trigonometry, model wiring, distributional claims and measurements are outside its kernel. FormalGen rejected an altered statement.

## Where the autonomous chain stands

There is a real transition from uncertainty to a usable measurement here. The old archive cannot determine the new readings, and a short reference transcript certifies a whole class of reliable experiments. The reference, sparse prior, angular comparator, residual construction, margin formula, inference schedule and patch objective were supplied. The learner chose directions and composed experiments from previous groups. It did not invent those ingredients or decide to change its own experimental language.

The next discriminating question is whether a learner can **discover the shared reference and the operation that cancels it** from observed intervention traces, or detect that no such common reference exists. Before another run, challenge any claimed discovery with the fixed signed-axis bypass, equal-cost direct inference and a case in which the same earlier records admit incompatible next actions.
