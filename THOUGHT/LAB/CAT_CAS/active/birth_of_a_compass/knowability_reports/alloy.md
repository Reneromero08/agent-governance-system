# When a measurement destroys its successor

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads

Research-Gate: diagnostic self-play, irreversible loss and failed comparison for compass-counterfactual/055

[Plan](../../../../_research/gates/compass-counterfactual/055.plan.json) · [Protocol](ALLOY_TEST.md) · [Result](../../../../_research/gates/compass-counterfactual/055.result.json) · [Pairs](alloy_pairs.json) · [Ledger](alloy_ledger.json)

**STOP_LOCAL_TUNING.** The first weight update changed what the Compass measured. At all 70 live decisions where a previously recoverable distinction disappeared, the third policy chose the same action as the first on those inputs. The recursive updates did little to address these failures. No policy could meet the registered two-link test on the actual files. The simpler image rule also left fewer pairs confused.

## What changed

[Complete disclosure](spool.md) let every strategy recover the same history at each stage. Here a comparison consumes both adjacent signal blocks and produces one combined block. Its mean can be compared with a new neighbor. The internal boundary is gone. Unknown and reference strips undergo the same sequence. At each choice the controller sees current reference comparison bits, boundaries and the surviving candidates. It chooses one comparison to read on the unknown. Positions are ordered, raw values hidden. One pass per possible unknown.

On 24 source files the Compass tried alternate first actions and followed its current procedure to the end. It counted which pairs of references still shared a terminal result. [Eigen Buddy](alloy_eigen.py) fit these failures from agreement patterns and proposed boundaries. Each update used the preceding controller's consequences. The same 2,622 rehearsal states gave 8,488 forced choices and 91,823 pair labels per update. Confusions among those labels numbered 7,877 → 7,601 → 7,589. The three parameter states and their differing label digests are in the [training packet](alloy_policy.holo).

We supplied the fusion rule, practice schedules, representation of pair comparisons, objective, optimizer and evaluation procedure. The weights learned to score possible fusions. The [controller](alloy.py) built a different adaptive comparison tree per file. It did not invent a new physical operator. The frozen weights transferred without fitting to 24 board files and 24 plots. Each family contains 576 reference rows, all distinct within each file. No raw strip repeated across families. Within prose there were 568 distinct strips overall, within optics 526. These are software comparisons on archived bytes and grayscale pixels.

## Competitive result

Unordered pairs left confused, lower is better. The privileged optimum sees the full values and can optimize the tree separately on every panel.

| Policy | Prose | Optics |
|---|---:|---:|
| Leftmost | 92 | 454 |
| Untrained weights | 30 | 400 |
| Immediate separation | 25 | 377 |
| Preserve disjoint readings | 25 | **367** |
| Random-order survival score | 27 | 378 |
| Empirical lookup on final training labels | 23 | 396 |
| First update | 23 | 378 |
| Second update | 24 | 385 |
| Third update | **21** | 376 |
| Privileged optimum | 0 | 315 |

The live policy improved by two pairs on prose relative to the best registered rival and lost nine on optics. With 23 residual prose pairs even a perfect result could not save the required 24. This became known after sealing. Optics had room to save 52. Live uniquely identified 534 and 353 signals. The empirical lookup uniquely identified 536 on prose despite losing on pair count. The disjoint rule identified 359 on optics. Pair loss and individual coverage are distinct.

On the 613 prose and 622 optics decision nodes visited by the final controller, resetting the weights changed 344 and 359 choices. Replacing them with the first update changed only 12 and 8. With the second update 34 and 20 changed. These are same-input substitutions. The table above uses fully independent policy rollouts.

## Where information disappeared

Each current cut is a surviving original boundary. A future comparison is specified by three increasing cuts i, j, k including possible outer endpoints. It compares the mean between i and j with the mean between j and k. Every future comparison has this form. Every triple can be exposed by joining away intervening cuts inside the two intervals. If an earlier answer already distinguishes the pair, the pair is resolved sooner.

For two candidate signals, collect every triple on which their answers differ. If this set is empty, all future programs fail to separate them. Otherwise, after an action that gives the same bit on the pair, the pair becomes permanently indistinguishable **exactly when the removed cut belongs to every distinguishing triple**. This is an intersection over the entire future experiment set. No search depth limit is involved.

[Lean](Alloy.lean) checked that blindness persists after deleting a cut and that every adaptive decision program gives the same output under blindness, even allowing nonadjacent surviving triples. The physical reduction to interval triples and attainability argument are separate. The [FormalGen check](alloy_proof.py) pins the statements, rejects a mutation and verifies the finite census independently of the action compiler.

| Terminal confusions | Prose | Optics |
|---|---:|---:|
| Impossible from the start | 0 | 298 |
| Lost along the chosen trajectory | 21 | 78 |
| Total | 21 | 376 |
| Lost even by the best full-information policy, beyond initial blindness | 0 | 17 |

The 99 lost pairs were individually recoverable before their fatal actions. Those choices occurred at 21 and 49 nodes. They cannot all be saved together. The privileged optimum leaves 82 fewer pairs in total than live.

### Was the registered witness possible?

No live link qualified. The stricter post hoc audit enumerated all reachable states where a link could start, including histories the learner never visited. Both children need at least two candidates and at least two possible next actions. Group and remaining cuts completely specify the physics. Exploring every first action and both replies, with those monotone size bounds, covered 10,831 prose and 8,849 optics states. Among these, 27 and 20 possible single links occurred on 13 and 10 panels. None chained through the same middle action. The audit counts a choice, child branch and following action once, regardless of how many pairs witness it. A two-link trajectory would require the next state and action to start another link. No such intersection existed. The control is too restrictive here. Keep its failure.

### A missing experiment

Consider two three-site reference catalogs. Both contain (0,6,2). The other strip is (0,6,4) in the first catalog and (5,6,2) in the second. All initial reference rows read false then true. Either first action is uninformative about identity. In the first catalog only merging left preserves identification. In the second only merging right does. The [replay](alloy_proof.py) checks the four response columns.

Any controller restricted to that initial evidence has to choose without knowing which intervention will destroy the answer. No change of weights can give certainty on both. One additional measurement on expendable reference copies could expose the difference before spending the unknown. The research question is whether the learner can generate and justify such a calibration experiment from its own failures. The two-catalog argument is a counterexample to universal success, with no estimate of prevalence on the transfer files.

## Evidence and costs

[Sealed programs](alloy.holo) · [Acquisition](audit_alloy.py) · [Independent grader](verify_alloy.py) · [Source manifest builder](alloy_data.py)

Live used 2,862 and 3,188 unknown comparisons. Repeating reference acquisition per unknown costs 168,434 and 183,325 comparison bits, with no sharing priced in. Reversal of reference labels changed zero live paths. The full replay measured 7.064 CPU seconds for training and loading the controllers, 1.862 for acquisition and sealing, 0.454 for grading, 15.470 elapsed seconds overall, peak 600,580 KiB. Post hoc census and formal checking excluded. No speed advantage claimed.

Plan c206b964c preceded the implementation. A singleton bookkeeping exception during practice was fixed before the first fit or holdout read. Code 4fea88ada produced both immutable packets. Grading stopped on a final comparison with two ambiguous leaves and no next action. The verifier now skips such terminals for successor tests. Grade mode checks both original pins before reading them. No training parameter, decision, budget or threshold changed. A clean check then reproduced weights, decisions and scores byte for byte.

Run beside this report.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_alloy.py check
../../../../../../.venv-linux/bin/python -B -W error alloy_proof.py
```
