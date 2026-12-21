# When a two-branch policy becomes a reusable operation

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_fusion.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning when a branching control can become a reusable operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim

Research-Gate: diagnostic finite construction, operator uniqueness and movement loss

[Persistent goal](GROWTH_TEST.md) · [Protocol](FUSION_TEST.md) ebfe22726
· [Composer](fusion.py), [reference](fusion_check.py) and [audit](audit_fusion.py)
2f42ed463 · [All trials](fusion_stream.jsonl) · [Independent proof](fusion_proof.py)

Run `python3 -B audit_fusion.py check` for byte replay with NumPy and
`python3 -B fusion_proof.py` for independent checks of the first valid
layer, Boolean uniqueness, intervention results and costs. Both passed.

**The controller certified the minimum worst reading count on all 38
fresh devices.** It improved that count on 21 and tied the previous
policy on 17. Both uncompressed searches hit their caps on eight.
Across all starts, the new programs spent 51% more movements.
There was no gain in coverage from carrying the two inferred truth
tables between devices. The construction of usable follow-up policies
within each device was the essential step for the rewrite.

## The failed proof and the new invariant

[Tally](tally.md) learned to count observable groups where a common
action failed. Its proof broke as soon as one reply could remove
several groups. Here I supplied a change of representation. Track the
set of starts on which a complete executable policy achieves the goal.
Initially those policies are ordinary action words. A restored lamp
probe selects which of two policies runs. Its success set equals

    (starts answering zero ∩ success of left policy)
    ∪ (starts answering one ∩ success of right policy).

At each depth keep maximal success sets and an executable witness for
each. If another policy succeeds everywhere an old one did, it can
replace the old one inside any later selector for purposes of coverage
at that depth. **This substitution need not preserve movement cost.**

Suppose a current policy already handles every start answering one.
Then a new question can use that policy on one and an arbitrary future
policy on zero. The best attainable success set becomes the union of
the one side and the future policy's success set. Both the upper bound
and its realization hold for every future policy. The corresponding
operation on a success bit x is q OR x. For the other orientation it
is (NOT q) OR x.

I supplied the selector, two proof obligations, the 16 Boolean functions
on two bits, permission to exchange children, promotion by composition
and a solver for commuting, extensive, idempotent operations. The learner
tested the candidates, chose orientations, constructed the concrete
follow-up policies, decided when all questions could be rewritten and
assembled the resulting programs. The auditor ran the old rule and
the new procedure on each board. All old cost checks failed. I made
the decision to try this new proof language. The learner did not
invent that decision or edit its own source.

The two proof obligations force the Boolean answers. At a point on the
fixed side the hypothetical discarded input could succeed, so the
upper bound must be one. To realize it a single actual policy has to
succeed at every such point. On the retained side both bounds force
the unknown input bit. Checking all 16 functions independently leaves
only codes 14 and 11, depending on orientation. A direct logical
compiler could skip this truth table search. The learned tables are
available from the second historical example onward. Clearing them
reproduced every policy, increasing fresh truth checks from 4,592
to 41,325. No discovery of a unique new Boolean law is claimed.

## Exact transition depth

Let D(S) be the minimum worst number of readings needed to control
starts in S. For a question q with reply sets Q0 and Q1, its first
legal reduction is at min(D(Q0), D(Q1)). All questions can be
reduced at the first depth

    H = max over questions q of min(D(Q0), D(Q1)).

The learner finds this threshold by promotion. The independent checker
instead decides both restricted control problems at each depth on the
original board. The equality follows from the two proof obligations
above. It applies to finite restored binary questions, total actions
and coverage ordered by inclusion, independent of the topology or how
many points a lamp marks.

If a complete controller is found earlier, stop. Otherwise, once all
reductions hold they keep holding at every subsequent depth because
old policies remain available. Each remaining composition unites an
existing success set with one certified answer side. Order and
repetition no longer affect coverage. At H, choose a retained policy
and cover its missing starts with as few of those sides as possible.
Add H to that number. This is exact since every deeper two-branch
composition is dominated by a legal substitution and every such
substitution is executable. When either side can be covered, one
orientation suffices because the opposite child can already cover
the other side in H steps.

The residual solver factors disconnected obligations, branches on an
uncovered point, caches remaining obligations and uses the maximum
available gain to prune. It restores every probe before branching.
The action and probe libraries are still built from full visible
calibration on small finite groups. No large-group scaling claim.

## Causal checks

The three old Tally predictions 5, 8 and 9 had already produced
policies taking 3, 5 and 5 readings. The new method proved those
three true costs. On the ten-point case, all ten questions lacked
an executable fixed child initially. One promotion produced 49
maximal success sets. All ten reductions became legal and four
further operations sufficed. This recovers the extra reading without
a supplied matching rule, pair size or special final step.

| Fresh result | Devices |
|---|---:|
| Reduction first valid after one promotion | 12 |
| After two | 22 |
| After three | 3 |
| Completed by ordinary composition before using a reduction | 1 |
| Exact result with the same caps and no reduction | 30 |

On row 17 all twelve questions failed the test at depths zero, one
and two. At depth three all twelve passed. Success sets of maximum
size 3, 5, 7 and 10 were available successively. A fourth reading
completed the 12-point board. The checker independently ruled out
earlier fixed children. On row 35, 94 of 96 questions failed initially
and all passed after one promotion. It then used 46 operations to
reach the certified optimum of 47. This is one promotion followed by
repeated use. The largest necessary horizon for the reduction was
three. No three successive changes of learning strategy were established.

Preventing promoted controls from serving as fixed children left zero
fresh devices with a complete rewrite. This ablation tests access to
the rewrite only. Direct binary composition still solved 30. Granting
a fixed branch without checking actual coverage predicted an impossible
depth on every fresh device. It grants the larger branch for free and
is an intentionally optimistic sham.

## Transfer and bills

There were 24 small rings, four product devices and ten larger rings.
Direct exact recursion checked every device through 16 starts. A separate
layout-aware proof checked all ten larger rings. For width w every
short side contains w mutually distinguishable points, so w−1 readings
suffice to identify one of them. The grader independently enumerated
all attainable success sets with that much depth left. Along the other
replies the remaining errors must be covered by intervals of width w.
Each chosen interval can actually be handled when the answer deviates.
Force an interval containing the first error, cut the cycle at that
interval and cover the remaining errors greedily from the first uncovered
point. Trying every possible forced interval gives the exact bound.

Both unrestricted decision recursion and uncompressed binary
composition hit caps on the same eight larger cases. The former
reached 100,000 beliefs, the latter 100,000 masks within a layer.
These are different work units. The comparison demonstrates
bounded feasibility. The layout-aware analytic alternative also
matched all ten large answers. The 96-state results were 47 and 47.

| Fresh bill over 768 starts | Old Tally | New composition |
|---|---:|---:|
| Independently matched optimal worst depth | 17/38 | 38/38 |
| Sum of per-device worst readings | 335 | 306 |
| Total readings over all starts | 8,270 | 8,322 |
| Probe and restore movements | 401,620 | 609,696 |
| Final control movements | 10,445 | 13,159 |
| Sum of per-device worst movements | 14,086 | 13,827 |
| Stored policy word symbols | 21,016 | 24,410 |

Calibration shared across arms cost 38,384 movements, 4,944 address
checks and 768 lamp readings. Compilation stored 45,754 word symbols
summed over 1,648 actions and 876 probes. Live promotion tested
131,761 selector products and 1,852,658 fixed-child fits. Residual
search visited 1,919 states and 2,026 branches. Direct recursion
attempted 12,911,075 splits including caps. All fresh live programs
passed on all starts and restoration checks. The complete recorded run
took 16.25 seconds wall and 16.22 CPU including historical cases,
all controls and verification. CPU seconds were 0.49 live, 0.52 cold,
1.97 prior, 5.97 direct, 6.30 binary, 0.73 independent ring checks
and 0.10 verification. Recorded peak was 420,704 KiB. Replay took
16.06 seconds wall with 84,500 KiB peak. No timing qualification.

## The next unresolved wall

The new method spent more aggregate movements on 29 of 38 fresh boards,
including every large one. Even though some policies lower the worst
reading count, their common branches can be expensive. The learner's
proof drops a policy as soon as its success set is dominated. That is
valid for the supplied reading objective. It discards information
needed when two ways to succeed have different prices. The open test
is whether the learner can discover what its own substitution rule
forgets and change its notion of dominance. No movement objective was
retroactively added to this run.

The post-score audit found a concrete failure of that substitution
at 136 leaves across 34 fresh devices. On row 3, only start 2 reached
one leaf. The kept five-pulse program handled starts 2 and 7. A
discarded two-pulse program handled just 2, which was sufficient.
Yet even free terminal movements could save at most 13,159 pulses
against an aggregate excess of 210,790. Any substantial recovery must
change how the controller asks and restores its questions.
