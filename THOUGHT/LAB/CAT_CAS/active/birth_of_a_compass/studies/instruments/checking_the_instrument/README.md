# Can the Compass check its own claim of impossibility?

**Yes, if it can test the task through an independent intervention.**
In 812 fresh simulated worlds, starting with a short intervention
produced the right forecast in all 692 worlds with a usable comparison
and withheld in the other 120. At the moment of decision **726 worlds
still had multiple compatible wiring diagrams**, up to 37. The remaining
diagrams agreed on a usable comparison or ruled out every comparison.

The simulator supplied an important new ability. The Compass could
temporarily change a task channel and replay the same event. It also
knew how those changes propagate and had a bound on read errors. If
the test followed the same faulty wiring as the instrument under
review, it falsely declared all 692 solvable cases impossible.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## The question being checked

[Hidden groups](../../geometry/hidden_groups/README.md) found that calibration
pulses could exclude a comparison. Just 2% bit errors made that rule
discard valid comparisons. What observation could expose the mistake?

The forecaster has two explanations for the same training history. At
four of six anonymous handles they agree. At two they disagree. Each
hidden channel may reverse its answers. A reference where the forecasts
agree can calibrate a disputed reading if they use the same channel.
A group containing both roles is called mixed.

In the [first registration](PROTOCOL.md), commit `6de941ca`, we
sampled four fresh worlds for each of the 203 ways to group six handles.
We kept the previous training, split, ordinary votes and four untouched
starts for judging expected forecast loss. All 812 fits correctly
recovered the roles from anonymous previews. The evaluator generated all
panels for paired comparisons. The policies received neither the wiring
nor an indication of which instrument was faulty.

## An independent check

The [task instrument](bench.py) uses a phase register per hidden channel
to choose whether to reverse ordinary readings. An intervention toggles
that register briefly through a handle. The observer asks what changes
elsewhere. It sees the sign of a frozen noisy event behind a fixed private
mask at each handle, with new read errors. Restoring the register after
each command preserves the original task and votes.

The Compass addresses the two disputed handles A and B. Apply neither,
A, B and both, then repeat. Each reference produces one of four
histories up to a constant reversal. Time runs left to right.

| Which controls reach the reference? | Ideal response |
|---|---|
| Neither | 00000000 |
| A | 01010101 |
| B | 00110011 |
| Both, with a double toggle cancelling | 01100110 |

Different rows differ in four places, even if one is complemented.
One bit error per row still leaves a unique response type. We drew
uniformly among the eight possible single errors and no error in each
row. This is a bound on each row, independent of the passive instrument's
error rate. The [policy](audit_policy.py) retains every partition
consistent with every response. It can refute a claimed absence of
links or reject a particular proposed link. An empty family means
the assumptions failed and the check cannot decide.

The full check costs 48 readings and eight toggles. The original
12-tick passive panel costs 72 readings. Together they use the entire
128-unit budget. Full review measures the structural claim. To issue
a forecast the learner must spend less on measurement and leave funds
for two [sequential decisions](../../inquiry/when_to_stop/README.md).

## First panel and the missed target

The independent check made the following judgments on the same 812
worlds, with no wrong structural verdict under its error bound.

| Passive panel | False refusals caught | Genuine refusals supported | Bad links caught | Sound links supported |
|---|---:|---:|---:|---:|
| Clean | 0 | 120 | 0 | 692 |
| 2% bit errors | 141 | 120 | 1 | 550 |
| Permuted rows | 82 | 33 | 513 | 184 |
| Split each group by role | 689 | 120 | 2 | 1 |

With 2% passive errors the policy that intervened only when about to
refuse corrected all 141 false diagnoses. **Only 33 became correct
forecasts**, below the registered target of at least half. The other
108 ran out of budget. In 64 cases the refusal came at tick eight or
later. Even perfect votes need at least 14 readings per stage, while
at most 24 remained. Checking only refusals also left 213 wrong
forecasts under permuted rows. Starting with the full intervention
alone got 683 right, with nine timeouts and 120 genuine refusals.
[Primary results](results.json)

## Spend only what the decision needs

We recorded the first results and froze the [follow-up](FOLLOWUP.md)
in `43a85cb3`. It uses a second set of 812 worlds with disjoint seeds
and the same generator. After each command, the [shorter check](prefix.py)
stops reading handles whose response type is settled. It requires both
addressed handles to rule out constant responses, then stops as soon as
all remaining diagrams imply one specific link or exclude all links.

On the fresh panel the shorter intervention averaged **32.89 units**
against 56 for the full one. The first 812 worlds were used to diagnose
the problem. The table below covers only the fresh 812, with 2% bit
errors on the passive instrument. Policies starting with the intervention
skip passive measurement entirely.

| Policy | Correct | Wrong | No link | Out of budget | Mean cost | Test loss |
|---|---:|---:|---:|---:|---:|---:|
| Passive | 460 | 1 | 275 | 76 | 100.64 | .9288 |
| Full check on refusal | 497 | 1 | 120 | 194 | 112.38 | .9231 |
| Short check on refusal | 557 | 1 | 120 | 134 | 107.34 | .9138 |
| Full intervention first | 685 | 0 | 120 | 7 | 93.41 | .8932 |
| **Short intervention first** | **692** | **0** | **120** | **0** | **70.46** | **.8922** |

The passive rule wrongly refused 155 times here. A full check on
refusal converted 37 of those to right forecasts. The shorter one
converted 97, meeting the follow-up target of half. Both inherited one
false positive link because neither checked a positive recommendation.
Starting with the shorter check answered all 155 correctly.

Correct means recovering the binary distinction across all 16 states
up to polarity. All 692 answers from the last policy also agreed with
the separate controller. Loss is expected squared forecast error on
the four untouched starts, with 1 for withholding. Sampling can still
produce a wrong forecast in a different run. [Both policy panels](prefix.json)

## Where the check fails

**A shared fault can make two worlds observationally identical.**
In [the first world](records.jsonl#L1) the task has one channel.
Handles 1 and 2 (counting from zero) are disputed. A faulty meter
separates them from handles 0, 3, 4 and 5. If the intervention goes
through that same meter it confirms the split. Now build a second
world with two actual channels matching that split and copy the first
world's orientation to both. The ordinary votes, passive panel and
intervention responses are identical. Only the first world has a
usable link. Changing a real task register distinguishes the worlds.

We rebuilt the twin and checked all three observations in every world.
There were 692 pairs with opposite structural answers on the first
panel. The shared fault produced a no-link verdict in every one.
The passive panel alone proposed three links by chance in the split
condition, explaining the difference between 689 and 692. This is an
existence argument about indistinguishable observations. The copied
orientations do not estimate the prevalence of such twins.

**A rate cannot replace a bound.** In the fresh worlds, disconnected
controls yielded 812 invalid checks. With independent 2% errors in
the intervention traces, multiple errors can hit a single handle.
The full check gave 758 correct structural verdicts, 53 invalid and
one false link. The short check gave 797 correct, 12 invalid and
three false links. Earlier stopping can hide later evidence of a
broken assumption. The original panel also produced one false
refusal with the short check under this stress.

## Verification and replay

[Audit.lean](Audit.lean) proves the code separation, unique link
responses under the error bound, transfer of a no-link conclusion,
preservation of the truth under partial observation, and the
obstruction when two worlds present the same evidence. The proofs
take the intervention law as an assumption. [FormalGen](verify.py)
checks the 13 theorem dependencies and links the [response](evidence_unique_response.json)
and [exclusion](evidence_exclusion.json) receipts to both numerical replays.
The [tests](test_audit.py) check all 203 partitions and every binary
prefix through eight ticks, joint cost, early stopping and failure cases.

[Primary records](records.jsonl) and [fresh records](holdout.jsonl)
contain the latent maps for scoring, roles, pulse histories, frozen
scores, votes and intervention traces. Pulses and votes use hexadecimal
strings, traces use integers, and the low bit comes first. The shorter
policy reconstructs decisions from the traces through a single-bit
callback. The primary simulation verified restoration of 207,872
sensor rows, 350,784 pulse cells and the task registers after 19,488
temporary toggles including paired controls and twins. These totals
cover evaluation work across conditions. Per-policy observation budgets
are separate from simulator and enumeration costs.

Run here with NumPy 2.3.5, Lean 4.35.0, Lab FormalGen and managed disk
scratch. The verifier runs both replays.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_audit
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Remove the guarantee that the intervention reaches the task. Give the
observer several routes, with at least one independently connected,
and ask what evidence can identify a reliable route. Include worlds
where every route follows the same faulty meter and require the
observer to preserve both explanations when the evidence is identical.

carrier: catalytic_tape
geometry: task-channel partitions consistent with partial interventions
tape-native loop: borrow, toggle, sample, uncompute, restore, verify and select
repro: python3 -B verify.py
hardware dependency: none
