# Can the Compass check its own instrument?

**The offer rejected in [Active inquiry](../../inquiry/active_inquiry/README.md)
became the best calibration check when only new cases were reversed.**
The two forecasts agreed on its answer, so it could not choose between
them. That agreement gave the learner a way to test the instrument on
new territory without knowing which forecast was right.

On 512 fresh worlds, revisiting familiar cases fixed every global
reversal. When only new cases reversed, the familiar check failed in
all 512. Checking the previously unused new pair recovered all 512 at
almost the same cost. Reversing only the disputed pair defeated both
checks, even together.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## The experiment

[When to stop](../../inquiry/when_to_stop/README.md) found that repeated evidence
could support the wrong forecast under a systematic reversal. The
[registration](PROTOCOL.md), commit `32e27fd3`, specifies five policies,
eight reversal patterns and two shuffle controls. Every registered
threshold passed. The same worlds are paired across conditions.

Each predictor saw 6,000 honest training episodes from six starts,
learned two tied parity forecasts, and chose an anonymous future
coordinate and an informative pair as before. Both forecasts predict
opposite signs at opposite endpoints. There are three roles.

| Role | Exposure before calibration | Forecasts |
|---|---|---|
| F, familiar reference | Used for training | Agree |
| D, new reference | Only unlabeled previews | Agree |
| Q, disputed pair | Only unlabeled previews | Disagree |

The learner knows which pairs are familiar. It gets sensor bytes and
paired endpoints. It gets no physical IDs, correct labels, reversal
flags or input from the controller. It freezes both forecasts and the
choice of all three pairs before sampling. Novelty is fixed relative
to training. Calibration episodes do not reclassify an input.

Each stage alternates endpoints. For k votes matching the first
forecast after n readings the two evidence ratios are `3^k/2^n` and
`3^(n-k)/2^n`. Stop at 200 for either or decline if both are at most
.01. All stages together have **128 readings**. An unfinished decision
at the limit becomes an abstention. Nothing reads an unused suffix
to decide. The evaluator generates all panels for matched comparisons.

A reversed stage exchanges full four-component targets between each
pair of adjacent, opposite starts. On an agreement pair, repeated
disagreement with the shared prediction signals a reversal. On Q,
the apparent winning forecast is exchanged if the chosen reference
indicates reversal. The [policy](calibration.py) never sees the mask.

## All eight reversal patterns

Every cell below gives the outcome for **all 512 worlds**. Right and
wrong refer to the recovered partition across all 16 physical states,
up to global bit reversal. Hold means the policy declined to answer.

| Mask | Reversed roles | Unchecked | Familiar | New reference | Diagnose | Guard |
|---:|---|---|---|---|---|---|
| 0 | None | Right | Right | Right | Right | Right |
| 1 | F | Right | Wrong | Right | Right | Hold |
| 2 | D | Right | Right | Wrong | Wrong | Hold |
| 3 | F and D | Right | Wrong | Wrong | Wrong | Wrong |
| 4 | Q | Wrong | Wrong | Wrong | Wrong | Wrong |
| 5 | F and Q | Wrong | Right | Wrong | Wrong | Hold |
| 6 | D and Q | Wrong | Wrong | Right | Right | Hold |
| 7 | F, D and Q | Wrong | Right | Right | Right | Right |

Diagnose measures both references separately, then uses D to correct Q.
It got the orientations of both references right in 512/512 cases in
each row. Guard instead declines when the references conflict. It
avoids a false correction in row 2 but forgoes a valid correction in
row 6. Agreement between the references offers no protection in rows
3 and 4. Unchecked reads only Q.

### What each check cost

Mean observations in row 6, where both previously unseen pairs reverse.

| Policy | F | D | Q | Total | Right / wrong / withheld | Test loss |
|---|---:|---:|---:|---:|---|---:|
| Unchecked | 0 | 0 | 21.79 | 21.79 | 0 / 512 / 0 | 1.3867 |
| Familiar | 22.07 | 0 | 21.79 | 43.86 | 0 / 512 / 0 | 1.3867 |
| New reference | 0 | 22.01 | 21.79 | 43.80 | 512 / 0 / 0 | .8737 |
| Diagnose | 22.07 | 22.01 | 21.79 | 65.87 | 512 / 0 / 0 | .8737 |
| Guard | 22.07 | 22.01 | 0 | 44.07 | 0 / 0 / 512 | 1.0000 |

Test loss is the expected mean squared forecast error on six starts
never used for previews or fitting. Abstention forecasts zero and
costs 1. All 512 corrected cuts in row 6 also agreed with the separately
trained controller. The controller has its own sensor and never supplied
calibration evidence. [Results](results.json) include all role costs,
conditional loss and error, transfer counts and abstention reasons.

If every panel was uniformly shuffled, New reference withheld 512/512
at a mean cost of 52.32. If only Q was shuffled, it withheld 507/512,
answered correctly four times and incorrectly once. The error rate
among those five answers was 20%. Each shuffle uses one independent
permutation of the full panel and keeps its prefixes fixed.

## What the Compass can identify

Suppose feedback flips by one fixed but unknown bit inside each
**known group** of inputs. Different groups may flip independently.
For two deterministic binary forecasts, the following criterion is
necessary and sufficient for their possible noiseless observations
to be disjoint.

**Some group must contain both an input where the forecasts agree
and an input where they disagree.**

An agreement establishes that group's orientation. A disagreement
then distinguishes the forecasts. If no such group exists, each
group contains only agreements or only disagreements. Flipping just
the latter groups makes the second forecast reproduce every reading
of the first. An adaptive learner with the same history will keep
choosing the same queries in those two cases.

[Lean](Calibration.lean) proves both directions for arbitrary input
and group types, the adaptive history result and the binary correction
identity. The latter says the correction is right exactly when the
reference and query share the same reversal, given exact orientation
readings. The theorem describes which observations are informative.
It does not guarantee exact recovery from finite noisy samples.

In the experiment, a global flip puts all three roles in one group.
A change based on novelty separates F from the group containing D
and Q. An independently reversible Q can form a group by itself.
The policy must assume which reference applies. It cannot certify that
assumption from these readings alone.

### Can familiar and new checks together expose a reversal only at Q?

[The paired simulation](panels.py) constructs a second world by
negating all four latent signs at every odd-parity start. This is
the invertible partner used in the previous study. Every training
start and both references retain their signs. Both forecasts and the
visible previews remain the same. On Q the partner's honest output
has the law of the original world's swapped response. Permuting the
independent noise draws between opposite endpoints gives exact equality
of their output vectors. The correct partition changes on the hidden
half of the cube.

All **196,608 full response vectors** matched across the two worlds
(512 worlds times three roles times 128). The learner could access as
many as 128 in total. The equality check used the full simulated panels.
The separate controller is outside this observation model.

### Additional checks after measurement

[Enumeration](groups.py) compared observable sets for every pair of
binary forecasts and every partition of one through six inputs. Of
888,932 cases, 717,176 were identifiable and 171,756 ambiguous. The
criterion matched all cases. This extends the registered three-role
census and was added after seeing the experiment.

The [additional calculation](groups.json) also combines the previous
exact stopping distributions for two independent stages under the
joint cap. Conditional on finding the slow sign and sharing a reversal,
a reference and Q average 44.07 observations. The probabilities of
abstaining and of a wrong decision are about 5.35e-6 and 8.03e-12
respectively. If only one stage reverses, correct and wrong probabilities
exchange. Zero observed mistakes on 512 runs is compatible with a
nonzero error probability.

## Reproduce

[Vote records](records.jsonl) contain every seed, split, role selection,
preview, learned coordinate, frozen score, vote panel and paired-world
digest. For each role the three hexadecimal strings encode honest,
swapped and shuffled votes, earliest bit first from the low end. Frozen
scores give correctness, controller agreement and loss. The report
hashes the reconstructed decisions. The two sensor audits check
disturbance and SHA-256 restoration on 131,072 cached sensor rows and
32,768 old phase trials. No reversibility claim is made for the stochastic
simulation.

[FormalGen](verify.py) links the [mimic construction](evidence_mimic.json)
and [criterion](evidence_criterion.json) with the replayed numerical
evidence. The [tests](test_calibration.py) cover budget boundaries,
prefix isolation, all eight patterns, loans, two-stage stopping and
the group count. Use NumPy, the Lab FormalGen package, Lean 4.35.0
on PATH and managed disk scratch. Run here.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_calibration
python3 -B run.py --check
python3 -B groups.py
lean Calibration.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Hide which inputs share a reversal. Give the learner a separate
measurement that can connect an agreement to a disagreement without
revealing the correct forecast. Compare against an uninformative
connection and charge each additional reading to the same budget.

carrier: catalytic_tape
geometry: agreement and disagreement under shared group reversals
tape-native loop: borrow, disturb, read, uncompute, restore, verify and calibrate
repro: python3 -B verify.py
hardware dependency: none
