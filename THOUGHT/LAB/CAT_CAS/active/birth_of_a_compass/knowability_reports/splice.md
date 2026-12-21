# The Compass measured how its own experiments compose

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_splice.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inducing composition costs and generating safe order changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim

Research-Gate: diagnostic exact induction, associative alternative and constrained transfer

[Persistent goal](GROWTH_TEST.md) · [Frozen test](SPLICE_TEST.md) 399b96231
· [Learner](splice.py), [identity check](splice_identity.py) and
[grader](audit_splice.py) f26baa5d7 · [All trials](splice_stream.jsonl)
· [Post-score order proof](splice_proof.py)

Run `python3 -B audit_splice.py check` for byte replay and
`python3 -B splice_proof.py` for the rank, movement and order checks.

**An associative identity supplied the information in nine longer
experiments.** The learner recovered an execution law and used it to
reorder questions while preserving the first successful exit for
every start. On 24 new jobs it cut demand-weighted movements by 34.2%
against the supplied order. The direct accounting method matched every
chosen order. These results concern the sequence of existing questions,
with no new sensors and no change to what the exits do.

## What the learner discovered

An open program can stop or restore the original address and pass to
a continuation. It leaves a record (p, e, m, r) for each start. These
are the pass flag, incorrect terminal flag, movements and readings.
The learner saw program handles and records from physical operations
on a finite model. It started with a rational affine map of the two
input records. Pair trial ten contradicted that representation. The
learner enabled products of input features and refit the observations.

All 18 single programs took one reading. Including a constant, the
observed records had rank four in five coordinates. Four independent
handles supplied 16 independent pair trials. Their outputs included
a new direction. The learner selected the composite of handles 3
and 0 as a new operand and measured the nine additional pairings
needed to reach rank 25. It recovered the following operation for
running A and then, if A passes, B.

    p = pA pB
    e = eA + pA eB
    m = mA + pA mB
    r = rA + pA rB

On every trial the program returned to zero after measurement and
undo. Discovery cost 43 executions, 54 readings and 60 movements
including reversal. The learner supplied its own basis, contradictory
trial, promoted operand, coefficients and order preferences. I supplied
the records, affine and product language, promotion test, option to
compose handles, longest-branch representation, legal reordering
constraints and scheduling algorithm.

## A stronger alternative to another experiment

Within the unrestricted product language, removing the new operand
leaves rank 16. Adding rB − 1 to the predicted reading count gives
another law that agrees on all single pairs and fails on five of
the later trials. Multiplication of features mattered too. No
purely affine law survived the first ten pairs.

I added a separate mathematical control before scoring. Program
concatenation is associative. Could that identity predict the
unmeasured entries? Use homogeneous records with a leading 1.
Select the fifth basis direction from the already observed outputs.
Write M for the unknown bilinear map. Whenever M(x,y) and M(y,z)
are known, the equation

    M(M(x,y),z) = M(x,M(y,z))

is linear in the remaining coefficients. The checker starts with
only primitive pairs. One closure step raises the rank from 16 to
24. A second gives 25. The resulting map agrees with the experimental
law on a spanning basis and passes every associative basis triple.
No later measured product enters that derivation. Bilinearity makes
the basis check sufficient throughout the space.

The new experimental operand is necessary for this learner's
unconstrained full-rank test. Given the associative assumption, the
nine additional trials are independent verification. I supplied that
identity. The learner did not discover it. The ranks concern this
particular basis and product. Associativity alone need not uniquely
complete every partial table.

## How it changed its own questions

At each fork of a stored [Fusion](fusion.md) policy, keep the taller
subtree open and put the other subtree inside the exiting module.
This creates a sequence with a final fallback. Use the measured
device to execute each module separately on every start. For each
start, preserve its original first exit by requiring that exit to
precede every other module that would stop it. Set a latest position
so its complete branch stays within the original worst reading count.
This is an explicit restriction on possible improvements.

Compare free pairs in both orders using the learned rule on the
starts assigned to those modules. Other earlier exits eliminate their
starts. Later starts pass through both and pay the same combined
amount. For modules i and j, with passing costs c and assigned
frequency masses w, the direct difference in total movement is

    price(i then j) − price(j then i) = ci wj − cj wi.

The learner produced every margin from the execution law. The direct
comparison used the formula and confirmed them. Assign slots from last
to first, placing eligible modules with more pairwise losses later.
A module must have no still-unplaced successor and must meet its latest
position. Moving such a module to the end only moves the others
earlier, preserving feasibility. Retain the old order on a tie or
loss. The evaluator checks the proposed order even if discarded.

## Transfer and cost

| Total deployment movements | 38 historical controllers | 24 fresh jobs |
|---|---:|---:|
| Supplied order | 622,855 | 12,849,927 |
| Learned | 421,857 | 8,455,241 |
| Direct accounting | 421,857 | 8,455,241 |
| Shortest probe preference | 427,783 | 8,992,161 |
| Misaligned pair records | 608,903 | 12,229,095 |

The historical deployments weight all 768 starts equally. Live reduced
movements on 25 devices and tied on 13. Most of that gain was also
available to the simple shortest-probe preference. The learned ordering
beat that preference on five. It recovered 200,998 of the earlier
210,790 excess movements. The old Tally controls used 412,065 but
had higher worst reading counts on 21 devices.

Fresh cases are synthetic rings with disjoint blocks, randomized
initial order and positive nonuniform demand. Across 888 distinct
starts, 15,126 weighted uses were priced by replaying each start and
multiplying by its demand. Live improved 23 jobs and tied one. It
beat shortest probe first on 19. These job frequencies and supplied
orders are part of the experiment. No general traffic claim follows.
The sham rotates addresses on one side of the pair comparison while
keeping safety checks and a clean fallback. It lost to live on 23.

Every delivered plan preserved its reading ceiling. **Peak movements
increased on 13 historical and six fresh devices.** The objective here
was total weighted movement. The sum of per-device peak movements
changed from 13,827 to 14,203 historically and from 20,148 to 20,156
on fresh jobs. Optimizing for common paths can make a rare path slower.

Calibration cost 38,384 historical and 75,544 fresh movements plus
4,944 and 5,328 address checks and 768 and 888 lamp readings.
The libraries stored 45,754 and 79,014 pulse symbols summed across
devices. Model profiling evaluated 14,624 and 21,360 records,
simulating 1,058,056 and 1,412,403 movements and 14,780 and 20,472
readings. This work used the calibrated model. Paying those movements
on a physical device would erase the historical one-pass gain.
Live evaluated 22,816 and 36,144 pair predictions plus 27,712 and
40,944 forecast joins. Reordering retains the same words. The
historical and new policy trees stored 24,410 and 19,608 symbols.
Recording took 2.24 seconds wall, 2.19 CPU, including 0.25 for
induction and proof, 0.26 live, 0.14 direct and 0.93 verification.
Peak reported memory was 420,704 KiB on record and 40,724 KiB on
replay. Byte replay took 2.13 seconds. No speed claim.

## How close to the best legal order?

Sum each pair's cheaper orientation unless its order is forced.
This lower bound permits mutually incompatible preferences. Equality
certifies optimality on 23 historical and all 24 fresh jobs. The
grader also enumerated legal permutations through seven slots on
30 historical and six fresh jobs. Five historical optima remained
unsettled by those checks.

I resolved the five separately after scoring. Enumerate eligible last
slots until no deadline binds. Among remaining jobs with no incident
precedence edge, there exists an optimum sorted by increasing c/w.
Indeed, take two such jobs in inverted order with an intervening
segment. Moving the first to just after the second or moving the
second to just before the first preserves precedence. For both moves
to be nonimproving the segment's aggregate ratio would need to be
at least the larger ratio and at most the smaller. Adjacent jobs
obey the same exchange directly. For equal ratios a nonincreasing
move can remove an adjacent inversion in the free subsequence.
A dynamic program interleaves this sorted list with the few remaining
edge endpoints, respecting their constraints. The proof script replays
its chosen orders at every start.

The learner matched the best legal order on 37 of 38 historical
controllers. Row 28 cost 3,805 with a legal optimum of 3,697. The
aggregate constrained optimum is 421,749. The 108 remaining movements
cannot account for the 9,792 gap to Tally. Any larger gain requires
changing the modules, their exit assignments or the permitted question
structure. This closes local ordering work on this stream.

The more general opportunity is the associative completion. A system
could test whether its summaries support regrouping, infer effects of
untried compositions when they do, and use a failed identity to find
what its current representation forgot. That would need a probe of
the summaries themselves. The existing experiment assumes the four
record fields and the algebraic form.
