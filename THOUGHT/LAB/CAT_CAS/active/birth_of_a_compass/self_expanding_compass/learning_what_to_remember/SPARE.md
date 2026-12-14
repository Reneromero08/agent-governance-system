# Which question is worth asking when there is only one left?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game

Reader sixteen recovered a way to use the last one or two answers.
At the new width of 512, with 19 binary replies, it certified **116,134
of 22,238,720 triples**, up from 536, and retained every previous
certificate. An explicit hand rule matched the exact counts. The new
procedure still leaves 99.48% of triples unresolved.

## How the question changed

The parent had already isolated two live switches. It asked whether
any of the remaining possible switches were live. A positive answer
left a nonempty group. A single positive test of one switch would
find it but would usually say nothing about the rest. Instead, test
every member of the group except one. If the answer is negative,
the omitted switch must be the only live one in the group. Otherwise
try a different omission if time permits. Leave ambiguity open.

In the [sealed protocol](SPARE_PLAN.md) at `cce69146b` I disclosed
this control in advance. I supplied the place to intervene, the ability
to group an instrument's inputs, the comparison language, scoring and
an exact test for deciding when the evidence forces an answer. The
learner reopened the preceding EIGEN_BUDDY weights and used the old
observation law and stopping test. It reproduced a failure with
switches 0, 1 and 2 on a six-switch simulation at seven replies.
It searched 512 programs on nonempty groups of two through seven.
The search did not read previous test records or the new evaluation.

Eight programs tied at 16 resolutions, 727 answers and 3,763 addressed
fields. The selected `[5,0,5]` asks about names on either side of a
moving middle pivot, omitting the pivot itself. Every negative first
reply ends the search, so the middle instruction is irrelevant.
This explains the tie. On development widths 9 through 12 it certified
296 triples against 95 for the parent and 122 for individual probes
with the improved certificate test. All three certified 42 singletons,
202 pairs and 35 quadruples. The predeclared 512 test follows.

## Exact coverage under a noiseless overlap sensor

A query returns one iff it contains a live switch. Any nonempty
set of switches is possible. A certificate must identify the whole
set with no prior limit on its size. The three middle columns count
certified triples. The hand rule omits from the beginning of the list
and ties the learned totals at each width. Only the last width is new.

| Switches | Reply cap | Parent | Individual | Learned | All sizes, learned |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 9 | 14 | 24 | 96 | 232 |
| 32 | 11 | 32 | 54 | 408 | 937 |
| 64 | 13 | 66 | 111 | 1,734 | 3,816 |
| 128 | 15 | 132 | 226 | 7,154 | 15,413 |
| 256 | 17 | 268 | 454 | 28,932 | 61,835 |
| 512 | 19 | 536 | 908 | 116,134 | 247,475 |

At 512 the total includes all 512 singletons, 130,816 pairs and 13
quadruples. The partition in [spare_bounds.holo](spare_bounds.holo)
accounts symbolically for all 2^512 − 1 possible nonempty sets.
It groups outcomes of the [inherited search](stop_partition.py)
by forced names, optional names and answers already used. It checks
that the forced names hit every positive test, that every optional
subset is feasible and that counts match every binomial coefficient.
The new branch only runs where the parent could not finish scanning.
Cached single names and complete scans retain their original behavior.

## Why improving only the ending cannot help further

Consider a fixed prefix, including the positive answer about remaining
names. There are b optional names with every nonempty subset feasible.
At 512 there are 28,322 such prefixes with zero answers left, 87,828
with one and 14,155 with two. These are counts of prefixes, each of
which can contain many possible sets. A group of one is already known.
If b is at most the remaining allowance t, scanning works. Otherwise
b > t with t at most two.

* Two or more live names cannot be certified in this last case.
  Each live name needs a positive query hitting it alone among the
  live names or deleting it preserves every reply. The initial group
  positive cannot do this for two names. Excluding even one other
  name also requires a negative test or adding that name is feasible.
  That would need at least three replies. If all b names are live
  they need at least b replies.
* One query on a group of at least two can certify at most one
  singleton. Only a negative can exclude the rest. With two queries,
  the negative first branch can certify at most one, whether one name
  remains or it takes the last query. After a positive first reply
  no name has been excluded, so only the final negative could settle
  a singleton. This gives at most two in total.
* Each distinct omission certifies exactly one possible singleton.
  Thus t omissions attain the bound. Individual probes can force
  just one when t = b − 1 and every reply is negative.

This is a conditional optimum for every final group in the registered
tests. It allows arbitrary adaptive subset questions there, with the
same binary overlap law. It leaves the earlier questions open.
[The post-score audit](spare_audit.py) separately executes the actual
last branches for 1,492 distinct group-size and budget combinations.
It recomputes forced membership by deleting each possible name from
the largest admissible set, then agrees with all six totals using
the same prefix counts. The argument above and Python counts are
separate from the two lemmas checked by Lean.

## Fresh simulated panels and actual cost

[The scored trials](spare_results.holo) used 42 new passive panels
across all six widths. The learned reader certified 14, leaving 28
open. Each other method certified 12 and left 30 open. All four
spent 576 answers in total, gave zero wrong answers and restored
the borrowed tape. The learned reader certified six of six singles,
six of six pairs, two of 18 triples, zero of six quadruples and zero
of six sets of seven. Both extra triples occurred at width 256 and
shared switch 218. This sample gives little evidence about the choice
of pivot. The exact counts tie the hand rule even when identities
differ.

The hand and learned policies each addressed 11,658,815 scalar fields,
up 19.2% from 9,779,578 for either individual scanning method.
Equal answer budgets leave a difference in work. The simulations
use the same author's fixtures and assume stable noiseless wiring.

## Replay and next falsifier

Run `python -B run_spare.py check` followed by
`python -B spare_audit.py check` in this folder with the Lab Python
and Lean environment. The first command fits again, reloads in a
new process, audits the change and recomputes the sealed trials and
coverage. [Retention](retention16.holo) covers 1,325 legacy and 960
previously written values with maximum drift about 1.33e-15, locked
parameters and exact rollback. FormalGen rejected a mutation of the
negative premise. Lean checked the [two omission lemmas](Omit.lean)
without axioms. The second command checks [the branch records](last_branches.holo).

The next limitation is upstream. Even an unrestricted decision tree
with 19 binary replies has at most 524,288 terminal records. Preserving
all singletons and pairs leaves at most 392,960 for larger sets.
This counting ceiling may be unattainable. Test whether the reader
itself can locate the costly earlier decisions, change the grouping
strategy and preserve all small cases under both reply and field
budgets. Keep these scores and traces out of fitting.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the requested groups and outstanding supports, read, undo and verify SHA-256 restoration
repro: python -B run_spare.py check
hardware dependency: none
