# The Compass inferred hidden relationships and forecast the consequences

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: bash section.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes

Research-Gate: compass-counterfactual/103

**All four panels passed the preregistered comparison.** On 6,144 interventions first executed after the forecasts were committed, the Compass identified the entire set of affected inputs 4,190 times. The strongest alternative did so 3,830 times. Sharing information between output decisions added 360 exact forecasts, or 5.86 percentage points. The Lab decision is **ELIGIBLE_FOR_REVIEW**. The maps missed 372 broken combinations of working repairs. They cannot authorize a release.

[Plan](../../../../_research/gates/compass-counterfactual/103.plan.json) and [protocol](SECTION_TEST.md) at 9acf750d9 · [Forecasts](section_forecasts.json) at ec81d2d10 before answers · [Registered result](../../../../_research/gates/compass-counterfactual/103.result.json) · [Gate](section_gate.json) · [Answers](section_answers.json) · [Per-model scores](section_summary.json)

![Four panel totals and two recorded combinations of successful patches](section_evidence.png)

## What the learner actually knew

The same twelve [archived V4 models](recast.holo) and their existing input batches from [102](recast.md) supplied the task. They were originally initialized for local software experiments. Precision changes came from actual CatOS V5 handoffs. Both sides execute in FP64. A patch selects which state values to restore from the lossless version. Every challenge is a new combination of real state interventions. No new model families, new input rows or production incidents were tested.

Each isolated [reader](section_reader.py) received a binary intervention table and a binary failure table for one model. It saw an independently permuted order of actions, input columns and response columns. It never received model parameters, activations, gradients, addresses, physical row groups, sender names or the earlier geometric readout. The supervisor imported numeric libraries, forked a fresh reader and the child restricted file opens, sockets and process creation before reading the packet. A denied open was checked each time. The judge and archive loader necessarily had access to both versions. These process boundaries and the supplied source are inspectable, without a claim of adversarial sandbox certification.

All methods could use the 11,235 old observations plus 24,576 newly executed calibration batches, 2,048 per model. Calibration included 24 additional full/empty checks. The first fifth of shuffled calibration determined which predictor to fit again on the full calibration set. The random challenge seed was drawn only after sealing the resulting [models](section_models.bin). Twelve readers submitted predictions on anonymous test actions, with no outcome feedback. The forecast commit contains no challenge answers. The judge verified the commit before execution.

## What was learned

I supplied the available representations, objective, oriented grouping algorithm, margin estimators and validation procedure. The opportunity to share linear cuts was informed by the earlier [privileged analysis](phase_slabs.md). The learner could select a constant, a nearest neighbor, randomized trees, separate linear cuts or a shared representation. It determined whether to share, which responses belonged together, which way each inequality faced, and all coefficients and thresholds. No number of axes or pair identities was supplied.

All twelve independently selected the sparse shared model. For each variable response $r$, it predicts success when

$$
s_r\,(w_{g(r)}^\mathsf{T}(2x-1)-b_r)\leq 0.
$$

Here $x$ is the restoration mask, $g$ is the inferred grouping and $s_r$ sets the orientation. The all-pass region is the intersection of these halfspaces with the relaxed cube. Its vertices need not be binary. The actual interventions are binary points. The all-restored corner passes in each learned map. The learner used 8 to 10 directions per model, 103 total for 163 variable responses. These counts are model complexity, with no claim of minimal dimension or unique physical recovery.

The reader merged responses only when their fitted directions agreed up to sign and the oriented empirical success or failure sets were nested. It then refit the group jointly. Of 60 shared pairs, 33 use opposing thresholds to form a bounded interval and 27 place two cuts in the same direction. After unblinding, **every proposed pair belonged to the same underlying input job**. The ordinary models accounted for 27 of 31 eligible pairs and the analytic models for 33 of 36. Seven eligible pairs went unrecognized. The gate required sharing on at least three models per family and at least 75% correct pairings. Each family had six sharing models and 100% observed precision. These are empirical correspondences. The task provides no guarantee of exactly reconstructing a hidden physical normal, nor that this grouping procedure is unique.

## A falsifiable example

On 271102, action 315 combines two previously working repairs of 654 and 700 entries. The new patch restores 690 entries. Only row 2 failed. The Compass predicted exactly that row. Independent sparse fits predicted no error. In the learned coordinate for rows 2 and 3, the two parents score −0.590 and −6.051. The new combination scores +0.903. That exceeds row 2's +0.418 boundary while remaining within row 3's +2.368 boundary. A coordinatewise splice of two points may lie outside the line segment joining them, so two successes do not guarantee a successful splice.

On the same model at action 357, the Compass predicted a clean return while row 7 failed. The separate fit identified it. These are the first cases in archive order in each direction where one method identified the full nonempty failure set and the other missed it entirely. Indices start at zero. [Reproduce the two examples](section_evidence.py).

## Exact scores and costs

Every panel contains 1,536 interventions, with 256 per sender. A single incorrectly forecast row loses the entire intervention. The preregistered minimum was 31 additional exact masks against the best eligible rival and 16 over both causal controls on **each** panel.

| Method | Ordinary random | Ordinary splice | Analytic random | Analytic splice | Total |
|---|---:|---:|---:|---:|---:|
| Elected shared sparse | 924 | 1,084 | 1,122 | 1,060 | 4,190 |
| Separate sparse / election without sharing | 820 | 1,031 | 999 | 980 | 3,830 |
| **Margin** | **104** | **53** | **123** | **80** | **360** |
| Shared dense | 364 | 623 | 1,016 | 962 | 2,965 |
| Separate dense | 270 | 701 | 853 | 899 | 2,723 |
| Extremely randomized trees | 70 | 729 | 106 | 491 | 1,396 |
| Nearest neighbor | 21 | 712 | 26 | 481 | 1,240 |
| Modal mask | 10 | 696 | 10 | 372 | 1,088 |
| Always clean | 0 | 764 | 2 | 517 | 1,283 |
| Rotated inputs | 8 | 69 | 12 | 32 | 121 |
| Shuffled teaching replies | 6 | 6 | 8 | 23 | 43 |

The no-sharing election selected the separate sparse fit on all twelve senders. Across all queries, sharing gained 685 exact masks and lost 325. It improved 23 of 24 sender-by-stream comparisons. The exception was 271102 on splices, down two. Counts on a shared sender are correlated. No independent-trial significance or population estimate follows.

**Why exact masks matter.** Only two of the 3,072 fair random actions passed entirely. Predicting failure somewhere would look nearly perfect there. Locating all wrong rows was much harder. Across both streams, the elected rule caught 17,405 of 18,887 failed rows and raised 860 false alarms over 187,904 total row decisions.

**Why the map cannot certify a patch.** Among 3,072 splices of working parents, 1,791 actually broke. The Compass flagged 1,419, missed 372 and raised 113 false alarms. The separate model missed 531 and raised 60 false alarms. Exact failure sets for the broken splices were recovered 976 times versus 790. A prediction can prioritize a native check. It cannot replace that check.

[Fit and forecast cost](section_cost.json) plus [judgment](section_judge_cost.json) was 757.13 seconds wall, 720.23 CPU seconds, peak reported process RSS 447.51 MiB. This is the maximum process reading across the harness and descendants, not a simultaneous memory sum. Control arms shared observations. The gate bills the full harness time to both sides, plus the full family intervention bill on each panel. Training and validation of the alternatives are included. Prior archive acquisition, Git waits and subsequent verification are outside this time. The packed model file contains all candidate families including forests and controls, 39,153,784 bytes. This trial measures predictive advantage at matched observations, with no per-method speed claim.

## Verification and replay

From this directory the following commands check the saved predictions, native challenge, independent arithmetic and figure. The standalone map reads frozen learned rules and permutations. It does not require the neural model or gradient files.

~~~bash
python3 -B section_map.py
bash section.sh check
root=$(git rev-parse --show-toplevel)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/.venv-linux/bin/python" -B section_verify.py
python3 -B section_evidence.py
~~~

For a single forecast use `python3 -B section_map.py SENDER MASK`, with the archived sender ID and a hexadecimal restoration mask. The [map reader](section_map.py) recomputed all 6,144 candidate forecasts without the original model. The [independent checker](section_verify.py) reproduced both random streams, checked disjointness and parent validity, and compared native forward and inverse operations with separate integer shear arithmetic on all 41,955 distinct historical, calibration and challenge actions. It also recomputed the registered counts and withheld job relationships. It shares the native coefficient generator. It did not independently refit the learner, audit resource usage or prove the isolation implementation.

The [run driver](section_run.py) supports `bash section.sh replay` for a full deterministic refit using the captured seeds. The checks above used the sealed fit and replayed the interventions. No second training run was used to select a result. See [source pins](section_ledger.json), [calibration](section_calibration.json) and [post-fit seed and digests](section_draw.json).
