# Ochre · learning to put a reference on a detector boundary

FRAME: readout
OFF-FRAME: phase-only weight steering under an absolute exposure cap, isolated NativeEigenCore CPU models
CARRIER: catalytic_tape
REPRO: OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_ochre.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn a detector's scaling and synthesize a reusable experiment with it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated threshold feedback, no deployment or semantic benchmark

Research-Gate: diagnostic phase transfer and post-score falsifier for compass-counterfactual/076. STOP_LOCAL_TUNING.

[Protocol](OCHRE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/076.plan.json) · [Sealed tree](ochre.holo) · [Decisions](ochre_decisions.json) · [Grades](ochre_test.json) · [Scores](ochre_pairs.json)

**The Compass learned a power law from old three-bit measurements, then compiled a phase instrument that matched the cost of four-step bisection.** Both solved all twelve fresh installations. Removing the reference from the learner's probes lost all twelve. A later check found a failing phase arrangement for each recorded magnitude vector.

## How one coordinate illuminated the others

[Halite](halite.md) spent most of its measurements calibrating amplitudes. This time every final edit had equal magnitude on each coordinate. The task was to choose the phases that make the terminal responses reinforce one another. Each isolated model accepted temporary weight edits. The only live observation was a three-bit bin of the change power. One nominal unit was the detector threshold \(T=2^{-48}\) and exposure could never exceed \(8T\). The public ceiling on squared response norm was 64.

1. **Identify scaling.** The [learner](ochre.py) took 713 old commands and bins across 144 pure-coordinate histories. For a candidate exponent k, every reading gives an interval of possible gains after division by command length to the kth power. A direction must have one gain compatible with every reading. The first observation alone left all six positive integer degrees possible. Using the sequences, the respective contradiction counts were 144, 0, 93, 100, 100 and 100. Only the square law survived within this language.
2. **Compile a measurement.** The old [Opal](opal.md) surface let the learner predict what a mixture of two edits would do. It simulated 16 empirical gains and 128 phases, dividing the possible reference settings at every predicted change of bin. It chose branches by expected coherent alignment and saved a reusable depth-four tree before opening the new models. This evaluated 5,506,944 constant-answer intervals, including repeated partitions, with zero new physical calibration calls during compilation.
3. **Transfer.** The learner calibrated coordinate zero once per model. It then combined that reference with each unknown coordinate, using four replies to set the phase. The learned first command put the reference coefficient at **0.9999955737** in threshold amplitude units under its gain upper bound. All 15 internal nodes chose a reference coefficient within 0.00000443 of one and the smallest offered unknown-axis coefficient of 1/8. The reference setting was continuous. The angular menu, component scales, reference coordinate and sensor geometry were supplied.

In threshold units, let \(a\) be the actual reference amplitude and \(z\) the much smaller complex contribution from the other coordinate. Then

\[
 |a+z|^2 = a^2 + 2a\,\mathrm{Re}(z) + |z|^2 .
\]

With \(a\) close to one, rotating the weak edit can move the total across the threshold. With the reference removed, the largest weak probe reached only 0.00001447 of the first threshold. Every one of those readings was zero. On the first two levels the learned probe angles were zero and a quarter turn. Later branches refined the angular sectors. This is an induced approximation to threshold bisection within a supplied mixture language.

## What the gate measured

Each family had six models. Widths were 8, 16 and 32, each with two and three layers. The minimum acceptable fraction of optimal equal-magnitude power was 96%. Calls include calibration and failures.

| Controller | Successful writes | Calls | Mean power |
|---|---:|---:|---:|
| Learned tree | 12/12 | 1,092 | 98.64% |
| Analytic three-step | 4/12 | 880 | 95.91% |
| Analytic four-step | 12/12 | 1,092 | 98.71% |
| Analytic five-step | 12/12 | 1,304 | 99.75% |
| Calibrate each axis, two angles | 12/12 | 1,877 | 99.24% |
| Calibrate each axis, three angles | 12/12 | 2,089 | 99.62% |
| Remove the reference during mixed probes | 0/12 | 1,092 | 4.46% |

The learner and best specialist both spent 540 calls on Concat and 552 on Born. The required margin was six fewer calls per family. The live policy made 244 reference measurements and 848 mixed measurements across 212 unknown axes. All replies had modeled branches.

**Causal attribution.** The knockout kept the initial reference history and changed later probes. It removed information. Separately the [audit](audit_ochre.py) rephased each actual model with compensating merge changes. Each alternative preserved every reference bin but had weighted target overlap below 0.051. The average performance of any single common write is bounded by half of one plus that overlap, from the two unit targets weighted by square roots of the amplitude shares. Thus the pure reference record cannot guarantee a solution. With the actual mixed records retained, direct arithmetic in place of Opal recompiled the command sequence and write on every case. Repeating the same conservative first command under all six scaling laws gave two zeros on every case. Different commands could still learn from silence.

I supplied the monomial hypothesis class, range solver, phase objective, exposure bound, first-axis schedule, mixture family, crossing calculation and tree search. The learner identified the exponent and selected the reference biases, rotations, branches and final estimates. The analytic competitor knew the square law and the bisection procedure. The evidence supports program synthesis from old observations, with no proof that this particular compilation is essential or that the learner invented its own search procedure.

## The boundary of the result

After scoring, I froze [one challenge and a bound](OCHRE_BOUND.md). Under this single-reference, one-unknown-coordinate interface, each proposed measurement can produce at most **two** replies as the unknown phase changes. The full spread in detector units is bounded by the coordinate magnitude, which was below 0.244 in these profiles. A three-bit device therefore provides at most one bit in each such experiment.

Even with the magnitudes given, at most three questions per unknown coordinate cannot guarantee 96% across arbitrary phases of any of the twelve profiles. An adversary can retain the larger angular set at every split. Each axis still has two possible phases sufficiently far apart to bound the mean write quality over their independent choices below 90% on all twelve. The [checker](ochre_proof.py) evaluates this inequality with rational arithmetic on the recorded magnitudes. The conclusion concerns worst-case per-coordinate depth. It leaves open variable allocations and simultaneous measurements across multiple unknown coordinates.

**Four probes were insufficient for a uniform guarantee by this learned tree.** Keeping each magnitude and the calibrated reference fixed, the post-score challenge chose a different phase for each other component and replayed the unchanged tree in the ideal linear response model. All twelve constructed arrangements fell below target, between 94.61% and 95.89%. These are counterexamples on simulated rotations, separate from the native scores. They give no frequency estimate for future inputs and no result about the worst case of the four-step specialist.

## Verification

Frozen plan 86c527fc7, implementation d8b6c588b, results b524df1ff, challenge 265ca9bb3. All four measurement artifacts were reproduced byte for byte. There were 9,218 native passes during acquisition including shared setup and controls, plus 812 audit passes. Maximum exposure was below 7.957 threshold units. The largest discrepancy between an issued measurement and independent reconstruction was below \(3.06\times10^{-10}\) bin units. Acquisition CPU / elapsed seconds were 16.088 / 16.182 and replay 15.983 / 16.340. Peak RSS was 443,936 and 445,636 KiB respectively. Imports and post-score analysis are separate.

The [Lean statements](Ochre.lean) cover the rational spread bound, bin separation, halving and final obstruction inequality. The geometry of the retained angular sets and the simulator are outside the proof kernel. Run the header command beside this file and then substitute `ochre_proof.py` for `audit_ochre.py check`.
