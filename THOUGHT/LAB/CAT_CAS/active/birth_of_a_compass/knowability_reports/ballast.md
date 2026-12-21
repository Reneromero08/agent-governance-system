# Ballast | Which discoveries can a different experiment replace?

FRAME: calibration
OFF-FRAME: bounded observations of unknown additive actuators
CARRIER: catalytic_tape
REPRO: python3 -B audit_ballast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning which safe experiments generate new safe experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic registered stop on ranking and separate dependency certificates

[Goal](GROWTH_TEST.md) · [Protocol](BALLAST_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/016.plan.json) f1817f343 ·
[Controller](ballast.py) and [meter](audit_ballast.py) 120ac5b94 ·
[Gate](../../../../_research/gates/compass-counterfactual/016.result.json) ·
[Prices](ballast_pairs.json) · [Receipts](ballast_stream.jsonl) · [Last packet](ballast.holo)

**Equal-cost successes can leave different future capabilities.** On
job 52 the Compass used three contacts to measure handle 8. It could
have used three to measure handle 1. Both would have succeeded. With
the first result, reaching the target required at least five further
rounds. With the second, it required six, even allowing the learner to
go back for handle 8. Here and below jobs start at one and handles at zero.

The reverse also happened. Earlier on that same job, the Compass took
handle 6 when taking handle 13 would have saved one future round.
Across 794 equal-price substitutions over 69 solvable devices, the actual
choice saved one round 74 times, lost one 53 times and tied 667 times.
These are overlapping comparisons within fixed histories. They measure
earliest possible access after the decision, with every later legal test
in a round granted in parallel. They do not estimate a policy win rate.

## What the Compass did

[Canopy](canopy.md) forced every correct repair to reveal the same full
answer. Here a customer asks for just one calibration. The bench supplies
18 offsets and independent unknown errors. A command can add or subtract
each actuator once. Every possible signed reading must stay between
−1 and 1 on each axis. The answer is the actual sum. Only the selected
program touches the meter, which restores its borrowed bytes each time.

Two unknowns have component range at least four, so any informative
command must isolate one. Its nominal sum must vanish to allow both
extremes. Hence the exact menu comes from balancing the unknown offset
against signed sums of calibrated loads. The response reveals its error.
Success alone is constant across the candidate assignments. Without the
readings, no nonzero offset becomes available. All 69 successful target
commands used information beyond that initial menu.

I supplied this law, the candidate residual sets, a shortest-recipe
compiler, five scoring features, a deletion test and an update rule.
The learner chose the calibration order, synthesized signed programs
using its discoveries, and replayed solved jobs to identify dispensable
steps. It taught itself 41 ranking updates on 29 jobs. It persisted five
weights through .holo across all 72 jobs. Its programs differed from the
initial priority on 34. No holdout scores or latent loads entered training.

## Two kinds of necessity

The [independent checker](ballast_check.py) reconstructs the stream and
shortest possible contact costs with bitsets. Each round it grants all
currently safe measurements, retaining their true loads. Any other safe
policy can know only a subset by that round. Conversely all those readings
can coexist, so the bound is attained under free parallelism. Saturation
certifies the residual wall. Jobs 7, 41 and 67 stopped with 13, 13 and
7 unreachable handles respectively, including the target. Every arm
returned each complete reachable calibration in those cases.

**Registered test.** Withhold one handle permanently and repeat saturation.
Both members of a counted link must be necessary for the target. The
parent must occur in the actual child program and omitting it must make
the child impossible. Six jobs achieved two successive links, 31 one,
32 none. The longest strict chain was two. [Audit](ballast_audit.json)

**Separate analysis after scoring.** Four jobs required seven rounds.
Why so many when few individual readings are indispensable? On job 21
no individual link qualified. The following sets describe what every
route had to acquire, in order.

| Earliest round | Read at least one of these handles | One path in the actual programs |
|---|---|---|
| 1 | 9, 11, 12 | 11 |
| 2 | 5, 10 | 5 |
| 3 | 13 | 13 |
| 4 | 6, 17 | 17 |
| 5 | 2, 16 | 2 then 16 |
| 6 | 1, 7, 15 | 1 |
| 7 | 8 | 8 |

Withholding **all** handles in any row prevents **every** handle in
the next row, even with all other experiments available indefinitely.
A set can be necessary while each member has a substitute. This condition
does not say that any single member suffices. These groups are properties
of the realized system. The controller never received them.

The [cut checker](ballast_cuts.py) selects nonempty subsets of consecutive
earliest levels ending at the target. It minimizes total group cardinality
by working backward over every subset satisfying the omission test. It
rechecks each selected edge with explicit vector sums and finds a path in
the actual recipe graph visiting all groups in succession. Extra steps
are allowed. All 69 solved jobs had such a [certificate](ballast_cuts.json).
Of 270 prerequisite groups, 218 contained multiple handles. These
set dependencies preserve the distinction between six necessary transitions
and two individually indispensable links.

### Why the depth result generalizes

In any finite service with reusable observations and a monotone safety
menu, remove an entire earliest level. Even granting every earlier
observation, no later experiment can be first to escape the surviving
set. The full levels therefore always supply a chain of necessary groups.
Conversely the first acquisition times in any such chain must increase
strictly. Its maximal length in groups equals the earliest parallel round
of the target. This explains why the existence of a long group chain
alone says little about strategy quality. Consumable materials or mutually
exclusive measurements can invalidate the parallel upper bound.

There is no fixed depth ceiling as the scalar bench grows. If the absolute
calibrated loads sum to S, all integer sums from −S through S are attainable.
Initially S is zero. The next safe offset has magnitude at most S, so the
new absolute load w is at most S+1. Shifting the old interval by 0 and
±w fills the enlarged interval. After k individual readings S ≤ 2^k−1.
A constructed family with offsets 2^i−1 starting at i = 0 and all errors
+1 attains that bound at every step. Each new reading requires every
previous load, and no larger offset is safe earlier. This is a deliberately
constructed family, separate from the random fixtures. A fixed priority
solves it. In two dimensions even two calibrated vectors (1,1) and
(1,−1) cannot synthesize (1,0) despite the component bounds.

[Lean](Ballast.lean) and [FormalGen](ballast_proof.py) verify four local
lemmas on integer coverage, growth, centering and strict time order.
The connection to the bench and the dependency results use the arguments
and independent computation above.

## Cost and decision

| 24 devices each | Learned | Largest first | Nearest to target | Fewest contacts | Saved vs best |
|---|---:|---:|---:|---:|---:|
| Scalar | 2,028 | 1,991 | 1,991 | 2,505 | −37 |
| Diagonal | 2,938 | 2,945 | 2,842 | 3,479 | −96 |
| Axial | 2,937 | 3,028 | 2,966 | 3,498 | +29 |

**Stop local tuning.** The 12-unit minimum was met only on axial devices.
Suppressing training saved 37 in scalar and lost 7 and 91 on the two
planar strata. Reversing the whole stream changed no programs or prices.
Every method solved 23 of 24 in each group and certified the remaining
obstruction. Calibration success does not establish a learning advantage.

| Method | Reads | Contacts | Total charge | Largest sum table | Recorded planner seconds |
|---|---:|---:|---:|---:|---:|
| Learned | 782 | 2,743 | 7,903 | 3,613 | 0.042 |
| Largest | 779 | 2,796 | 7,964 | 3,613 | 0.048 |
| Nearest | 776 | 2,655 | 7,799 | 3,141 | 0.040 |
| Fewest | 1,005 | 2,918 | 9,482 | 3,759 | 0.055 |

Charges include one per contact and four per scalar response. The sign
twin incurred the same charges as live. Live self-replay cost another
0.031 process seconds and 335,960 signed shifts of candidate sums.
Serialization and validation added 0.058 seconds. The peak serialized
weights used 103 bytes, packets 21,479 peak and 830,148 cumulatively.
Sum table counts exclude temporary copies and audit workspace. Timings
exclude startup, grading closed sets, offline causal checks and file I/O.
No speed claim.

The remaining question is whether a learner can construct a necessary
group **before** it sees the actual loads, then use that group to invent
a better experiment. A single discarded step can still be one of several
ways through the same obstruction. Treating every such step as a negative
example loses that distinction.

Run here with `python3 -B -W error audit_ballast.py check`,
`python3 -B -W error ballast_check.py check`,
`python3 -B -W error ballast_cuts.py check` and
`python3 -B -W error ballast_proof.py`.
