# A reward correction changed the next experiment, sometimes for the worse

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim

Research-Gate: diagnostic local revision effects and competitive loss for compass-counterfactual/030

[Protocol](APPEAL_TEST.md) · [Capability](appeal_capability.result.json) · [Competition](../../../../_research/gates/compass-counterfactual/030.result.json) · [Moonshot](REFLEX_TEST.md)

## Verdict

STOP_LOCAL_TUNING. One of five capability tests passed. Removing only
the last reward correction hurt on at least two machines in every family.
That establishes occasional beneficial changes. Sustained feedback and
source transfer failed in every family. The longest strict chain remained
two. No strict link required the parent's individual SGD step. The
competitive margin failed throughout. Retain the old objective as a control.

| Family | Live | Fixed pair reward | Cyclic false credit | Source reward / original | Best rival | Workers |
|---|---:|---:|---:|---:|---|---:|
| ring5 | 172 | 184 | 190 | 135 / 158 | 226 rotation, balanced | 420 |
| grid7 | 201 | 233 | 212 | 177 / 219 | 293 rotation, balanced | 588 |
| layer5 | 316 | 352 | 269 | 111 / 218 | 352 fixed | 660 |

Totals for orientation only. 689 live, 769 fixed, 671 false credit, 871
best rivals. Even perfect readout on the selected live columns would
allow at most 175 + 202 + 320 = 697 unique identities. The source
comparison independently restarts each machine with exactly the same
trained Eigen weights. Carrying the learned utility lost 23, 42 and 107
identities. Feedback versus the stronger of fixed and cyclic scored
-18, -32 and -36. The gate's nonnegative signal field records zero
benefit. Signed differences are in the capability receipt.

## What changed on its own

Each edit acquired one new column, updated a private EIGEN_BUDDY
NativeEigenCore, then restored the weights and measured history via
.holo. After identifying workers, the learner searched its own record for
the pair of experiments where its valuation most contradicted which
answers it needed. It altered its reward coefficients and saved only
those coefficients and weights for the next machine. It chose the edits,
comparison and correction. We supplied the detector, editable language,
five partition features, credit rule, projection algorithm and external
goal. FormalGen and Lean verified the [credit equivalence](Appeal.lean)
used to audit the comparison. No learned proposal is itself a Lean proof.

Eight source devices produced seven revisions and 80 gradient steps.
Thirty-six fresh devices produced 33 revisions and 360 steps. All 44 live
machines changed the weight digest. Only 30 target revisions had a
successor in the same family. Each cut kept the incoming weights fixed
and dropped just that correction. First choices matched. Later experiments
changed on 23 machines.

| Family | Cuts | Helped | Hurt | Same score | Live minus cut |
|---|---:|---:|---:|---:|---:|
| ring5 | 11 | 3 | 3 | 5 | +11 |
| grid7 | 10 | 4 | 3 | 3 | -7 |
| layer5 | 9 | 2 | 2 | 5 | +11 |

The sum of local effects was +15. A single +29 case more than accounts
for it. These forks start from different live histories and cannot be
added to estimate the value of the whole learning policy. On layer5
machine 3 the learner preferred edit 1 to 10 after credit counts 18 and
13. On machine 4, its next experiment sequence diverged at edit 3 and
identified 38 workers against 9 in the cut. Machine 4 then preferred
edit 5 to 2. This time live got 26 against 40 on machine 5. Indices
of machines and workers start at zero. Edit 1 follows the initial sensor.

## Depth and costs

Depth was zero on four machines, one on 29 and two on three. The four
strict edges occurred on ring5 0, grid7 9 (two children of the same
parent) and layer5 0. Among 193 parent-child links, 39 lost the child's
distinction on dropping the operand but retaining its readings, and
four passed both minimum edit tests. One link lost a distinction on
dropping only the parent update and it failed the operand test.
No extra depth is awarded for a reward change across machines.

| Family | Live scalar / actions | Best scalar / actions | Live columns / updates / corrections |
|---|---|---|---|
| ring5 | 11,842 / 1,489,654 | 6,681 / 463,715 | 220 / 200 / 19 |
| grid7 | 15,013 / 2,256,900 | 9,539 / 814,709 | 220 / 200 / 18 |
| layer5 | 16,212 / 2,451,062 | 16,132 / 2,217,087 | 220 / 200 / 17 |

Each using arm is charged the full source again per family. Best rivals
used 130, 132 and 220 columns with 0, 0 and 200 updates. Balanced readouts
are alternative decoders on the same acquired banks. The learning streams
always receive 027 feedback. No normalized channel mismatches, tape
failures or cap overruns. Separate from decision costs, 30 undo forks
cost 330 columns, 24,413 reads, 4,050,152 actions and 300 updates.
274 local forks used 1,489 columns and updates, 69,959 reads and
13,127,042 actions. Distance checks evaluated 455 words. Whole census
including controls took 31.11 CPU seconds, peak RSS 420,704 KiB. Byte
replay took 32.38 CPU seconds and independent checks 1.11 CPU seconds.
The verifier initially treated the balanced motion arm as a programmable
loop. The verifier alone was corrected to recognize the same initial
empty motion prefix with both decoders. All original observations,
learners and frozen decisions were preserved.

## Post-hoc inference about the geometry of credit

A critical reading may be replaceable. Remove question k from a successful
transcript. The surviving rivals are the ones that differ from the true
worker only at k among the asked questions. A substitute must distinguish
the true worker from **every** one of those rivals. Intersect the sets of
available questions that distinguish each rival. Any unused member
restores a unique answer at the same transcript length. The empty
intersection rules out a single replacement, leaving other strategies open.
This [exchange equivalence](AppealSwap.lean) holds for arbitrary Boolean
response tables. It was checked after scoring, with a mutated claim rejected.

On layer5 machine 0, worker 9 used columns 2, 3, 5 and 10. Dropping 10
let workers 7, 17, 23, 34, 39 and 51 back in. Column 6 excluded all six.
Across the three families 743 of 1,832 credited worker-edit incidences
had an unused one-question replacement. Of the rest, 1,008 were
indispensable even with the entire bank and 81 required a different
argument. Removing exchangeable credit would tie five and reverse four
of 33 chosen comparisons on the recorded paths. No alternative learner
was run. This is a per-worker existence certificate. It does not give an
observer the worker's identity in advance or guarantee the same action
works for all workers sharing a history.

The open question is whether the learner can preserve a *set of
interchangeable experiments* when branching on real answers and
challenge the assumption that they are interchangeable. The decisive
test would require one usable strategy per shared history, fresh devices
and causal removal of that representation. This census cannot authorize
another round on these machines.

## Replay

From this directory use the original byte comparison, independent
verification and post-hoc exchange checker in order.

```sh
py="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$py" -B -W error audit_appeal.py check
"$py" -B -W error verify_appeal.py
"$py" -B -W error appeal_exchange.py
```
