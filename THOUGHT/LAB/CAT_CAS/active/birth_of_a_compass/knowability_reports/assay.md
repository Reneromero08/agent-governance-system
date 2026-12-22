# A discovery can guide construction and disappear from the device

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_assay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, construct adaptive experiments from acquired calibration data
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads

Research-Gate: diagnostic adaptive calibration for compass-counterfactual/056

[Preregistration](ASSAY_TEST.md) · [Registered result](../../../../_research/gates/compass-counterfactual/056.result.json) · [Paired scores](assay_pairs.json) · [Per-file ledger](assay_ledger.json) · [Acquisitions and devices](assay.holo)

**STOP_LOCAL_TUNING.** The Compass beat the registered score margin on both families. Only one image and no prose panel passed the causal test. The gate required at least one in each. The persistent goal remains active.

## What the Compass built

On [MESSAGE234.png](../automorphic_instruments/one_digit/MESSAGE234.png), optical panel 2 counting from zero, the seven adjacent calibrations alone left 25 pairs confused. The Compass chose reference trees 228, 352, 426 and 0. Optimal device losses became 12, 10, 4 and 4. A planner with all 84 comparisons could do no better than four. Even the best fixed measurement order with full information left six.

Here is the third device. First compare and fuse samples 0 and 1. Then do the same for 2 and 3. Each comparison returns one when the left mean is strictly larger. The next measurement depends on those two answers.

| First replies | Third measurement | Source |
| --- | --- | --- |
| 00 | Compare the mean of 2 and 3 with sample 4 | Tree 352 |
| 01, 10, 11 | Compare the mean of 0 and 1 with the mean of 2 and 3 | Tree 426 |

Both measurements consume the block comprising samples 2 and 3. Its two proposed parents overlap without nesting. No single calibration order can include both. This is an exact incompatibility, and it explains why a device responding to evidence can exceed every fixed schedule. By itself this only explains this particular device. The stronger check allows every substitute device.

Keep the first calibration, all old bits and full freedom to rewrite the device. Every one of 429 possible single additions leaves at least five pairs confused. The best addition is 423. Keeping just 228 and 352 leaves ten. Keeping just 228 and 426 leaves seven. The two later acquisitions together reach four. With the second reply replaced by the earlier forecasts for choosing the third pass, the Compass selects 30 instead of 426 and the resulting device leaves nine. The first reply likewise changes the second choice from 0 to 352.

**Post hoc depth check.** The device needs nine distinct noninitial comparisons. All nine are covered by 352 and 426 alone. Removing the first calibration from execution leaves the same optimum. A second solution from scratch uses trees 7 and 249. Thus two passes are necessary and sufficient with hindsight. We observed three successive design decisions, two required calibration passes and zero evidence of a necessary third pass. [Independent reconstruction](assay_proof.py) also checks every single substitute on this panel using a second recursion.

## Competitive result

Each entry counts unordered identities left indistinguishable across 24 files after the stated number of reference passes. Lower is better. The cumulative total over four correlated budgets is the registered score.

| Family | Planner | 1 | 2 | 3 | 4 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Prose | Adaptive | 42 | 12 | 5 | 2 | **61** |
| | Frozen predictions | 42 | 24 | 13 | 7 | 86 |
| | Direct signatures | 43 | 31 | 25 | 7 | 106 |
| | Broadest coverage | 33 | 31 | 27 | 10 | 101 |
| | Random | 62 | 30 | 10 | 4 | 106 |
| Images | Adaptive | 409 | 331 | 310 | 308 | **1358** |
| | Frozen predictions | 409 | 368 | 353 | 341 | 1471 |
| | Direct signatures | 458 | 423 | 403 | 351 | 1635 |
| | Broadest coverage | 461 | 420 | 410 | 352 | 1643 |
| | Random | 413 | 354 | 338 | 329 | 1434 |

Savings were 25 and 76 against a required 24 on each. Against the strongest family comparator, file wins, ties and losses were 14/7/3 and 13/4/7. Against freezing predictions, the savings were 25 and 113. Using the most recent replies instead of forecasts for the next design saved 12, 3 and 2 pairs on prose and 37, 12 and 1 on images at successive decisions. These differences compare two choices from the same history and cannot be added to the frozen-policy effect. Negative control had zero differences.

The privileged fixed-order floor was two on prose and 307 on images. Unlimited adaptive calibration lowered these to zero and 298. Already by pass three, 20 prose and 14 image panels reached their adaptive floor. The space for proving a strict compositional gain was small. The benchmark measures efficiency in reaching a nearly accessible floor much more often than it measures construction of a capability.

## Attribution and cost

I supplied the sampler, exact planner, admissible measurement grammar and objective. The Compass sampled possible completions conditioned on experience, chose calibration orders and compiled branching measurements from actual responses. There was no Eigen Buddy update. The two incompatible probes were physically available in the original grammar. What became possible was a calibrated adaptive use of both. The certification rule requires actual measured columns. This result cannot establish autonomous invention of a new operator.

All arms used the same 576 practice signatures (48,384 comparison bits). Per family each had 4,032 initial reference bits plus 16,128 acquired bits in 96 passes. Live used 12,071 and 11,941 unknown comparisons, versus 11,932 and 12,331 for the best respective comparators. One full census including controls, archival extraction, sealing and scoring took 17.05 seconds wall and 47.87 CPU on this host. Peak parent and largest child RSS were 600,580 and 143,972 KiB. Up to 12 independent pairs of files ran in parallel. Runtime is a cost, with no speed claim. Prose had 561 unique strips, one shared with practice. Images had 525 unique strips, none shared with either preceding set. All files were disjoint by content from the earlier study. The image task identifies pixel strips and gives no evidence about the underlying mathematics depicted.

From this directory run ../../../../../../.venv-linux/bin/python -B -W error with [audit_assay.py check](audit_assay.py) and [assay_proof.py](assay_proof.py) separately. Plan 8ef96cdde, implementation fc67cc9a7. Replay reproduced all three artifacts byte for byte. [Verifier](verify_assay.py) reconstructed each terminal partition and checked the schedule universe against all 5,040 permutations. The [planner](assay.py) sees reference responses through a callback.

The next question is whether a learner can acquire an observation that changes which interaction it can physically perform. Test that by requiring the earlier outcome to construct the input for a later experiment, and allow the strongest rival to reproduce that input by any legal route. Count planning influence and execution necessity separately.
