# Mica · finding a legal experiment from failed edits

FRAME: readout
OFF-FRAME: black-box interventions on isolated NativeEigenCore value and merge weights
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_mica.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discover transformations from failed changes and use them to study rounding
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated fixed-point rounding of fresh weights, no hardware or language benchmark

Research-Gate: diagnostic transfer and post-score proof for compass-counterfactual/071. STOP_LOCAL_TUNING.

[Plan](../../../../_research/gates/compass-counterfactual/071.plan.json) · [Protocol](MICA_TEST.md) · [Learner](mica.py) · [Harness](audit_mica.py) · [Measurement](mica.holo) · [Decisions](mica_decisions.json) · [Test](mica_test.json) · [Scores](mica_pairs.json)

**All 640 single-handle edits failed the preservation test. The Compass combined those handles into 272 working joint edits across 32 installations.** Every joint edit preserved its required output on unseen inputs, changed the rounded response on calibration inputs and failed preservation when its first component was removed. Those edits unlocked measurements of rounding error under an explicit preservation contract.

**The competitive gate failed.** A simpler additive predictor given the architecture tied the learner on both complex readouts and won on both power readouts. The plan required three percentage points above the best alternative on every row. No further tuning on these cases.

## What the learner found

[Opal](opal.md) learned a squared distance from prior failed trials. I supplied the question of how to measure its angular derivative and a choice of four angles. Fitting on the 24 old cancellation coordinates recovered half the difference of opposite quarter-turns, with maximum scaled residual below \(2.13\times10^{-16}\). No single reading passed. On each new installation the learner applied that rule to anonymous weight controls, received real response vectors, extracted directions in the differential kernel and checked finite rotations. It never received the handle order, orientations, head layout, structural symmetries or consumer label.

For one handle the last-token response has the form \(A+e^{it}B\) after absorbing its orientation into the convention for the turn. A reversed handle uses \(-t\). Keys and queries stay fixed. The last token has zero padded curvature in this single-layer architecture. For this response and for its squared magnitude, the derivative at zero equals \([f(\pi/2)-f(-\pi/2)]/2\). The identity can fail for a different observable containing higher harmonics. A derivative of zero also fails to certify a finite edit. For example \(|1+e^{it}|^2\) has zero derivative at zero but changes from four to zero at a half-turn.

On each complex consumer, the learner found eight local rotations. In concat, each rotated one value row and counter-rotated its output column. In born, each rotated both head contributions and the corresponding alignment row in the same direction. The conjugation in the merge reverses the value phase. On each power consumer a ninth direction emerged. It changed the complex response on unseen inputs and preserved its power. There were no such exceptions on complex consumers. These are counts within the supplied family of phase controls.

[The audit](mica_proof.py) undoes the secret wiring after scoring and checks the integer phases of every path. All eight groups are represented and each learned basis spans the analytic space. The largest normalized test change for any promoted generator was below \(1.67\times10^{-16}\) against tolerance \(10^{-9}\). The smallest singleton and deletion failures exceeded 0.009 and 0.013 respectively. [Lean](Mica.lean) and FormalGen checked the quarter-turn algebra for power, the extremum counterexample, conjugate cancellation and the interference term over rationals. The network tests and wiring checks run separately in Python.

I supplied the primitive phase controls, probe alphabet, derivative target, kernel search and rounding scheme, response model library and acquisition procedure. The learner determined which measurements recovered the derivative, which handles to combine and how to orient them, which interactions to retain and what to measure next. All measurements were physically available on the disposable copy. Only valid changes could enter the rounding experiment. Cold reconstruction from earlier trials and direct quarter-turn arithmetic reproduced the same derivative, basis and downstream choices from retained evidence. There is no irreducible dependence on the stored program and no autonomous choice of research objective.

## Held-out rounding error

Values are mean percentage reductions in squared readout error relative to the unrotated four-bit simulation. Each row uses eight models and 256 unseen contexts per model. Larger is better. The strongest analytic competitor uses the additive model with true wiring. The last column holds the learner's discovered directions fixed and removes its learned correction.

| Readout | Compass | Analytic additive | Coordinate | Random | Independent | Weight error | Same directions, additive |
|---|---:|---:|---:|---:|---:|---:|---:|
| Concat complex | 35.92 | 35.92 | 33.49 | 22.30 | 15.34 | 5.64 | 35.92 |
| Concat power | 22.18 | 34.56 | 24.26 | 17.88 | 12.06 | 4.62 | 33.26 |
| Born complex | 17.14 | 17.14 | 13.83 | 8.66 | 8.43 | 4.51 | 17.14 |
| Born power | 22.08 | 23.32 | 20.31 | 13.65 | 16.28 | 7.18 | 23.32 |

Live calibration gains in row order were 40.9%, 33.9%, 23.2% and 32.1%. On held-out contexts 31 installations improved over unchanged rounding. Seed 73205 regressed by 0.72% after a calibration gain of 26.89%.

## The decision that lost the gate

On complex consumers the eight local rotations affect disjoint weights. With fixed per-vector scales the changes to the terminal complex output add exactly in real arithmetic. Measured additive validation losses were below \(4\times10^{-30}\). The learner selected no correction in all 16 cases. Power introduces a cross term \(2\operatorname{Re}(\bar u v)\) between complex changes \(u,v\). The global direction can also overlap local edits before rounding.

On all 16 power consumers a learned correction **improved validation prediction**. Fourteen selected pair interactions and two selected an offset. The prediction error fell by 11–30%. Yet compared with the additive controller using the identical discovered directions, the correction worsened the chosen calibration result on 13 models and the held-out result on ten.

Both controllers had identical first 44 measurements per power model, including the eight validation combinations. Of those 128 validation examples, 93 used the ninth direction. Across the 320 remaining choices the corrected model tried that direction 151 times and the additive model 15 times. Only one corrected final choice used it. In 13 runs the corrected controller never measured the additive controller's best calibration configuration. This identifies a change in acquisition, without proving those ninth-direction trials alone caused the loss.

The distinction between a continuous symmetry and a discrete command also matters. In units of \(\pi/8\), a quarter-turn is four ticks. Exact symmetric integer rounding with a fixed scale commutes with quarter-turns. Relative to local compensations, the extra concat generator advances every output path by **two** ticks per step. It reaches only two residues modulo four. The analytic global generator advances by one tick and reaches four. Born's learned generator reaches four as well. This describes phase classes, with no guarantee they all give different losses. On concat power, 11.08 of the 12.39 point deficit remains even with the angular basis held fixed.

## Reproduction and limits

Run the header command followed by `mica_proof.py` with the same interpreter. The independent record and replay matched the .holo measurement, decision archive, test and pairs byte for byte. The archive stores scores, commands, response digests and deterministic reconstruction inputs. Cold decisions used complete in-memory responses before they were reduced to digests.

The live controller used 1,280 diagnostic batch reads, 640 singleton checks, 272 promotion checks, 272 deletion checks, 2,048 rounded reads with 2,048 guards, and 93,238 internal prediction scores. The analytic additive controller used the same 2,048 rounded reads and guards, with no diagnostic probes. Coordinate, random, independent, weight-only and unchanged used 1,841, 2,048, 880, 64 and 32 rounded reads respectively, each guarded. The same-basis control reused discovery and spent 2,048 more. Test auditing used 272 generator reads and 256 final guard and rounded pairs. Preparation and grading each initialized 32 models and read their calibration originals. Grading read 32 unseen originals. The record took 59.17 process CPU seconds and 55.26 elapsed seconds with 388,120 KiB peak RSS. The replay took 60.05 CPU and 56.27 elapsed seconds. No production weights changed.

These are random NativeEigenCore instances on Gaussian inputs. Four-bit rounding is simulated. No deployment, semantic memory, training or speed claim follows. The next structural question is whether a learner can infer from its history which prediction errors actually reverse a decision, then design a measurement to resolve one. The gates so far leave that choice of learning objective to us.
