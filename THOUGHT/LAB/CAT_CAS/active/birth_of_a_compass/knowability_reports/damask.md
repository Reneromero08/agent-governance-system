# A four-bit instrument can learn a new distinction by giving up an old one

FRAME: readout
OFF-FRAME: one-pass observation of the Repair Geometry sensor
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_damask.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve downstream decisions by revising the measurement itself
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with the published simulated sensor

Research-Gate: diagnostic report for compass-counterfactual/059

[Preregistration](DAMASK_TEST.md) · [Programs](damask_programs.holo) · [Forecasts](damask.holo) · [Panel ledger](damask_ledger.json) · [Pairs](damask_pairs.json) · [Gate](../../../../_research/gates/compass-counterfactual/059.result.json)

**Eligible for review on the specified panels.** The Compass changed how it read an eleven-site sensor twice in succession on all 64 panels. Its average error beat every registered four-bit alternative in both families. It won only 32 of the 64 individual comparisons with the strongest alternative. The direction of the mean on new panels remains uncertain.

## What changed

Start with the [existing Repair Geometry sensor](../studies/cooperation/repair_geometry/NOISY.md). It gives twelve hits or misses per site. Three hits set a bit. After each bit the program can remember only one of sixteen states. Once it has read all eleven sites, only the final state reaches the estimator. Each event starts afresh. The measurement is software. The physical intervention and the sensor channel remained fixed.

On panel 5900000 the possible sensor words 181, 245 and 136 have the same four unread bits after site seven. Here are their states at that moment. Numbers name states only within a row.

| Readout | 181 | 245 | 136 | Distinct final likelihood vectors for these words |
|---|---:|---:|---:|---:|
| Initial | 6 | 6 | 6 | 1 |
| After first revision | 0 | 0 | 6 | 2 |
| After second revision | 9 | 7 | 6 | 3 |
| Deployed | 9 | 7 | 6 | 3 |

No downstream computation on state 6 and those same four unread bits can reproduce three answers. Even after the first revision, words 181 and 245 still give exactly the same evidence at this cut. The second revision changes an earlier transition. The [independent verifier](verify_damask.py) checks equality of pooled likelihood ratios with integers. These witnesses concern possible words of positive mass. The three words need not all have occurred on the sampled tape.

The [compiler](damask.py) chose the transition entries by comparing the present instrument's errors on the public calibration law. Each accepted change updated the uncertainty used to design the next. I supplied the search rule, including the loss, backward sweep and candidate transitions. A cold compiler with the calibration and no discovery history can rebuild the final program. There is no causal requirement for a new observation from the world between these revisions. This is evidence of program synthesis, with a specific limit on downstream repair. It leaves the autonomous discovery chain unproved.

## Cost and accuracy

Lower is better. Each entry is the paired mean excess Brier loss in millionths of the center forecast's excess. The comparison takes all 1,254 unqueried interventions of sizes five through seven. All six slots were paid for and predictions locked before scoring. Only the designated slot on each of 32 disjoint charts per family enters its comparison.

| Readout | Local | Balanced |
|---|---:|---:|
| Initial conditional Ward | 953,219 | 135,377 |
| One risk sweep | 816,575 | 88,988 |
| Repeated plain quantization | 885,049 | 130,913 |
| Last four bits | 960,173 | 944,823 |
| **Repeated risk revision** | **755,675** | **73,636** |
| Full word, unrestricted reference | 210,451 | 17,350 |

The advantage over one sweep was 60,900 and 15,352 against the registered minimum 10,000. The paired two-standard-error sensitivities were 124,481 and 17,160. The revised instrument won 15/32 local and 17/32 balanced panels. The census arithmetic is exact after rounding forecasts. Neither comparison establishes a reliable population advantage. These families share the same simulator. Detection alarms, other faults and other domains remain outside the claim.

The original, first, plain and revised programs each had certified rank eleven on all panels. The raw law had 507 distinct likelihood vectors each time, as in [Compass compression](../../../../_refactor/COMPASS_COMPRESSION.md). Every last-four-bits program had modular rank zero or one. Three terminal bits can support rank at most seven because the signed probability changes sum to zero across the eight outputs. Four bits suffice for full rank here. Full rank leaves room for a large estimation penalty.

Each family used 393,216 events and 51,904,512 sensor bits shared across arms. The clock and thresholding are separate. Each four-bit program has 352 entries, 176 bytes if packed. The Python implementation vectorizes independent events and uses machine integers. A receiver can store 16 counts and 16 by 11 double increments. The calibration payload took 106,841 to 107,057 bytes per panel. Construction also used the complete public response law. Across 64 panels the repeated risk algorithm tried 460 sweeps with 2,125 accepted site updates. The plain alternative tried 291 with 914 accepted updates. One sweep and direct retention are cheaper. The joint run including checks took 28.28 s wall, 27.83 s CPU and 600,580 KiB peak RSS. No runtime or total memory benefit is claimed.

## Capacity proof and retrospective audit

For a fixed reading, suppose one message lets a receiver recover both the old answer and the new answer exactly. Two words with different ordered pairs must have different messages. Conversely, sending the pair's index suffices at the terminal boundary. This is an exact bound on **output** size. A one-pass implementation may require more state along the way.

Both initial and final programs use sixteen different likelihood vectors. If the new answer determined the old one, the map between them would be a surjection of sixteen labels onto sixteen labels, hence a bijection. The new distinctions rule that out. Every panel necessarily trades away an older distinction. Across all 2,048 words per panel the number of ordered pairs ranged from **83 to 176**, requiring seven or eight output bits. Keeping every accepted sweep's answer together with the initial one required 186 to 1,450 different outputs. This concerns a single event. A reusable library can choose a program before the next event without storing all those answers at once.

The [post hoc audit](damask_capacity.py) also gave a decoder **all** earlier programs' prefix states on the same word, plus the complete unread suffix. At each cut after sites five through ten it compared the number of distinct records before and after appending the new terminal response. An increase at any cut proves that even the combined record there loses something the new program can measure. This happened in 390 of 425 accepted sweeps. All 64 panels exhibited at least two consecutive successes from the beginning, including 18 with eight. This is a stronger retrospective test of expressibility. It cannot show that earlier discoveries caused later ones. All prior raw bits would of course suffice.

The next question is whether a previous observation lets the learner choose a later measurement that no fixed program could match. The comparison needs a cold compiler with the same calibration, a schedule fixed in advance and a controller with all previous observations but no learned program cache. Repeated offline refinements alone cannot answer it.

## Replay

From this directory, using the repository environment, run

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_damask.py check
../../../../../../.venv-linux/bin/python -B -W error damask_capacity.py
```

[Runner](audit_damask.py) · [Frozen plan](../../../../_research/gates/compass-counterfactual/059.plan.json). Plan commit `53c22309a`, implementation `e739e3a71`. The replay reconstructed the same two packets, ledger and pairs byte for byte. All five compressed arms passed state reversal on every possible input on every chart. An independent solve reproduced the predictions. The capacity audit separately summed squared error over the actual held-out response tables in the recovered basis and obtained all twelve registered and reference scores without using the pricing Gram.
