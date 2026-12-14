# A learned price for continuing the search

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite

**The second edit reduced the work of proving the best plan.**
It completed 102 of 144 searches under the primary limit, up
from 32 with the first edit. A standard bound with the same
ordering exactly matched it. On the independently authored
challenge, the revised reader paid two units more than the
reference planner. It tied its own much cheaper greedy policy.

[Method](METHOD.md), [scale plan](SCALE.md), reader weights,
public policies and scoring code were committed at bba1888b
before the paid sessions and scale draws. Use the repository
Python environment with Lean 4.35 and run `python -B run.py check`.
Each step runs in a separate process and requires the saved bytes.

## One obstruction, two changes

The [first learner](apprentice.py) generated tables on which it
could simulate every possible reply. In development case 890057
the first and fifth columns both split six possibilities into
groups of 3, 2 and 1. The first column can strand a group of
three. Only the fifth lets one more question finish every group.
On its reply 0 stop, on 1 use the second column and on 2 use the
first. The total price over all six rows is 11.

On this ordering the original [builder](../growing_rules/grow_planner.py)
failed with all 108 single scores and all 11,664 ordered pairs
at both widths. Changing tie order can help on an individual
example. The supplied two-step feasibility test already identifies
the fifth column. This witness isolates one limitation of those
ranking programs. It does not exclude prior adaptive planners.

The machine generated 297 records of local executions from
112 development tables. The first 21 records reduced 480 possible
expressions to one. Reject a plan if any child fails. Otherwise
charge the number of rows reaching the question plus the sum
of the children's charges. The [first packet](cost.holo) retains
the examples, eliminating cases and recovered instructions.
I supplied the grammar, recursive interpreter and search objective.

After cold restart the [second learner](bound_revision.py) counted
3,533 completed branches that cost more than an earlier alternative
on 30 training tables. It applied the first rule to partitions of
row counts, starting from observed minimum prices where available.
Thirteen empirical minima overcharged possible abstract splits.
For instance a four-reply observation cost at least 39 in the
observed 15-row case. Abstract replies permit a bill of 30.
Using 39 as a universal lower bound could remove a better solution.
The [second packet](revision.holo) retains the corrections.

Given 48 strategies it chose the abstract floor, priorities by
estimated price then singleton count and number of replies,
large children first and early cutoff within a split. Selection
cost 1,711,229 counted operations over 1,440 fits. On twelve
separate validation tables it used 7,549 operations against 23,772.
The analytic comparison and a literal implementation isolate what
a programmer could supply without fitting. I provided the rule
for proposing corrections, the available strategies, the edit
schedule and the neural writer. This is a bounded revision of a
search procedure.

## Independent physical costs

[Neon's suite](../../neon_compass_aids/blind_bridge_suite_v2/suite_v2.py)
at 200aa47a supplies paid overlap probes and final decoders.
Aggregate baseline results were known. Only the public templates
entered [planning](plans.holo). Task identifiers, hidden targets
and challenge outcomes played no part in learning or planning.
There are three templates and just two distinct overlap tables.

| Policy | Solved of 30 | Probes | Reads | Total |
| --- | ---: | ---: | ---: | ---: |
| Direct-hit scan in row order | 10 | 163 | 13 | 176 |
| Four fixed probes | 30 | 144 | 40 | 184 |
| Fixed order, stop on singleton | 30 | 122 | 40 | 162 |
| Greedy, first edit, second edit, analytic control, each | 30 | 112 | 40 | 152 |
| Reference entropy planner | 30 | 110 | 40 | 150 |

The [original verifier](paid.json) recorded six correct refusals,
zero false certificates and 36/36 restored tapes for each method.
Both extra purchases were in the suppressed-triple family.

Three fixed queries can distinguish at most 11/16 pair cases
or 15/21 triple cases, counting the empty hypothesis. Four suffice
on both tables. Zero-based columns 0, 1, 2, 3 work for pairs
and 0, 1, 2, 4 for triples. The earlier 15/30 retrospective limit
concerns direct hits. Partial overlaps also eliminate hypotheses.
Uniformly summing over all possible rows gives an optimal cost of
50 and 65 probes for the two tables. Greedy already achieves both.
The sealed choices minimize that full sum. Tied optima can cost
different amounts on a sample.

## Equal planning budgets

The [144 fresh cases](scale.holo) are internal synthetic tests.
One work unit is a column inspection at an expanded state or
an attempted split. The primary cap is 200 units per row. The
table gives searches completed, counting proved infeasibility.
On positive cases the [independent solver](check_costs.py) checks
the optimum and every path. On negative cases it checks that
no decision tree exists at the given depth. Every comparison
agreed. A capped search can retain an unresolved family.

| Method | Cap 100 | Cap 200 | Cap 400 | Positive at 200 | Infeasible at 200 | Uncapped work |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First edit | 7 | 32 | 51 | 23 | 9 | 3,693,490 |
| One-step floor | 18 | 38 | 60 | 27 | 11 | 3,180,050 |
| One-step floor with learned ordering and cuts | 24 | 39 | 61 | 29 | 10 | 2,843,794 |
| Analytic prefix cost, original order | 93 | 99 | 112 | 88 | 11 | 978,618 |
| Second edit | 95 | 102 | 115 | 91 | 11 | 801,849 |
| Analytic cost with learned ordering and cuts | 95 | 102 | 115 | 91 | 11 | 801,849 |
| Literal rule with same strategy | 95 | 102 | 115 | 91 | 11 | 801,849 |

The [registered improvement](scale.json) was 48.6 percentage
points, above 20. With interruptions the revision consumed
302,993 units against 633,546. Uncapped it used 78.3% less work.
Greedy needed just 30,470 operations. It found a feasible tree
on all 116 feasible tables and hit the optimum on 45 without a
proof. Prefer that cheap control when feasibility is the goal.

The abstract book matches the uniform prefix-code bound on every
size through 32 at arities two through four. We independently
checked 47,368 ordered partitions. The analytic book took 276
entries across distinct scale configurations. Learning the book
required 9,385 partition checks at deployment. On the recording
run, full solves used about 4.35 CPU seconds for the first edit,
0.87 for the second, 0.87 with analytic replacement, 0.046 for
greedy and 1.74 for the separate verifier. These are observations
on a shared machine. Restart, model loading, training, verification
and proof checks are outside these timings and the search caps.
A repeat from the original weights rebuilt identical checkpoints.
The first and second cold training checks took 8.73 and 10.50
CPU seconds including loading. Fitting from scratch costs more
CPU than the savings in this single batch.

## Retention and limits

[Reader one](reader1.holo) and [reader two](reader2.holo) contain
the weights, provenance and hashes. The programs are decoded
from two groups of 64 base-four readouts relative to the same
widened parent. The old parameters were locked. The writes used
128 and 256 gradient rows. [Retention](retention.json) tested
the parent, both checkpoints and both rollback steps on all
1,325 original scalar prompts. Maximum error against the
16-channel reader was 6.67 × 10⁻¹⁶ or less at each step.
Erasing the edits recovered two blank slots. The 157 earlier
challenge failures were excluded from training. These tests show
transfer through the weights with a supplied interpreter. The
identical literal control establishes that the storage medium
confers no measured advantage here.

[FormalGen and Lean](kernel.json) verified [three lemmas](Cut.lean)
with no reported axioms. If a floor is valid at leaves and below
the charge plus child floors at every split, it bounds every finite
plan. Combining exact charges for finished children with floors
for the rest permits safe cutoff. The check rejects a changed
statement. The lemmas assume valid local inequalities. The finite
enumeration and independent replay check the implementation on
these cases. The kernel does not certify the Python or the learner.

Of 42 unfinished cases, 17 have identical complete signatures
for different rows. The other 25 are solvable, all in the
quantized-distance family. The next question is whether the
reader can distinguish an observational alias from a costly proof
and choose a different intervention for each. Preserve this
evaluation and use fresh data to learn the distinction.

carrier: catalytic_tape
geometry: public response partitions and unresolved hypotheses carried through a tree
tape-native loop: borrow a nonzero region, perturb through XOR, recover the instruction and reverse the transfer with SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
