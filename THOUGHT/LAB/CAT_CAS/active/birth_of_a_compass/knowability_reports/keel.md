# Keel | What the Compass can prove about its own blind spots

FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim

Research-Gate: diagnostic exact bounds and counterexamples, one closed panel

[Moonshot](GROWTH_TEST.md) · [Quay](quay.md) · [Protocol](KEEL_TEST.md)
ce5d9c2e5 · [Learner](keel.py), [checker](keel_check.py) and
[replay](audit_keel.py) 7905af721 · [Ledger](keel_stream.jsonl) ·
[Retained three-direction state](keel.holo) · [Post-run analysis](keel_limits.py)

**The Compass can certify a minimum number of independent changes from
its own measurements. We supplied the maximum.** The two met often
enough for the learner to use its discoveries in 87 subsequent decisions.
All 68 devices satisfying the promise finished within budget. On 55
individual decisions a device with one additional change direction could
have answered every question identically and killed the very next launch.

## A concrete difference in what to investigate

A launch u returns y = Mu and makes every future command v with
v·Gy nonzero fatal. Only the cumulative meter v·G(sum y) remains
available. The job is to make n independent launches on one specimen,
recover M and control a new target. The learner inherits a paid frame G0
from Quay. A silent change D = G − G0 has unknown factors and a supplied
rank ceiling r. Everything is exact. The symmetric part of GM is positive
definite. Each launch makes its own direction illegal thereafter.

On line 11 the first surprise in case 1 cost eight probes. From then on,
the learner aimed one probe per step to determine how strongly that
same change affected today's choices. It finished for 14. In case 4
it detected three independent changes, saved all three in the linked
archive, and later needed just two coordinates when one became invisible.
The learner computed these directions from responses with no stage labels.

| 8D example | Checks after each launch | Total |
|---|---|---:|
| No change, one allowed | 7, 6, 5, 4, 3, 2, 1 | 28 |
| One change, one allowed | 8, 1, 1, 1, 1, 1, 1 | 14 |
| One change, two allowed | 8, 7, 6, 5, 4, 3, 2 | 35 |
| Two changes, two allowed | 8, 7, 2, 2, 2, 2, 2 | 25 |
| Three changes, three allowed | 8, 7, 6, 3, 3, 3, 2 | 32 |
| Diagonal control, first shear | 8, 1, 0, 0, 0, 0, 0 | 9 |
| Diagonal control, latest shear | 7, 6, 5, 4, 3, 2, 2 | 29 |

The first five are different fresh maps, so the costs alone do not
isolate a change in the ceiling. The argument below gives the worst
case. The last two use the same map and move just the shear.

## The invariant

Let H be the space legal just before a launch and let p be the cumulative
response afterward. The new permission is the kernel of Gp on H, of
codimension one. Older individual constraints vanish there. The learner
tests a basis of the *predicted* kernel on H. All zeros certify the
next space even if the scale was wrong. Otherwise one more independent
query recovers the entire restriction. A zero nominal field also requires
the whole restriction.

Keep a count of independent discrepancies ever witnessed and a basis
for what remains visible of them on H. Every new H lies inside the
previous one. If Dp on H escapes the restricted span of earlier
discrepancies, the original Dp must have escaped their full span.
The converse fails. **Restriction can erase evidence of independence
but cannot manufacture it.** Increment the historical count and carry
the restricted span into the new space. Once the count reaches r,
the actual image of D is exhausted. Its restriction can be measured
by querying just the pivot coordinates of the surviving basis. This
explains how a first costly surprise can make later action cheaper
than a long series of confirmations.

An independent post-run calculation goes further. Let W_i be spanned by
the paid queries at time i and the eventual later launches. The latter
are known zeros of Gp_i. W_i lies between H_i and H_(i+1), so these
spaces are nested. On W_i compare the new residual column with all
earlier columns, which are available on W_i by restriction. Sum the
increases in column rank. This equals the **minimum rank compatible
with these linear observations**. Each increase forces a new global
column. At no increase lift the column by the same combination of
previous lifts. At an increase take any extension. The cumulative
responses p_i are independent by triangular change of basis from the
independent replies, so these assignments define a linear map, with
zero on a complement. This statement drops positivity for the minimum.
The lower bound applies with positivity too.

The retrospective minimum agreed with the learner's online count at
270/270 stages, including 77 increases. It ended below actual rank in
three cases. The audit uses future successful launches, which the learner
never sees ahead of time. Its count reached three on the strongest
examples. Of the 87 uses of the learned span, 15 needed no readings
and five used two remaining coordinates after witnessing three.

## What is unavoidable

For n ≥ 2 let m = n(n−1)/2. For deterministic, universally safe,
single-life policies with arbitrary rational maps, exact scalar
readings and integer commands, the worst-case extra meter cost is

| Allowed rank | Necessary and sufficient |
|---|---:|
| 0 | 0 |
| 1 | m + 1 |
| 2 or more | m + n − 1 |

This is a mathematical model with no finite coefficient alphabet for
the planner to exploit. The replay uses small integer generators. No
optimality for those generators alone is inferred.

**Lower bound on any path with one unused direction.** At time i
after launch i, let Q span all probes bought then, even outside H.
Every later command must lie in Q. Otherwise take a rational a
annihilating Q but nonzero on a later command. Choose b dual on
the response basis with values +1 on y_i, −1 on y_(i+1), zero
elsewhere. Add a sufficiently small nonzero multiple of abᵀ to G.
Positivity is open. Earlier signals do not change, current probes
miss a, and every later accumulated change cancels. The first affected
launch fails in one world before any decision could distinguish them.
This applies to adaptive choices and arbitrary orders. Independence
follows by testing a linear dependence against the earliest included
launch's constraint, then using invertibility of M. Thus at least n−i
probes are due at time i. On unchanged paths they sum to m. All 126
single deletions from the twelve quiet paths admitted explicit positive
twins with this cancellation.

**The extra one.** Suppose m always suffices with ceiling one.
On a quiet path every query must then lie in the space of future
commands, since they span all available query dimensions. At the
penultimate step the only query is parallel to the intended last
command v. Keep all earlier replies fixed. A rank-one change with
right factor dual to the penultimate reply can give this pilot a small
nonzero result. Two left factors can agree there and differ along the
current launch u. Their restricted fields on the remaining plane
are nonparallel, with no common nonzero last command. For example
(64,1) and (65,1) both give 1 on the second axis. The budget is spent.
Conversely, test d−1 predicted zeros in dimension d. At first
contradiction spend at most one extra call and witness one direction.
Every subsequent bill is at most one, already covered by d−1. If the
nominal field vanishes, the d reads witness a change by positivity.

**Why two can force the full bill.** Run against an actual rank-one
change abᵀ, leaving room for the preceding cancellation adversary.
Fix nonzero rational a. Start M near G0 inverse and b near zero.
Keep a nonzero on the remaining H. After each independent launch u,
choose y = Mu by an arbitrarily small rational adjustment of M fixing
all earlier responses. Arrange that G0 y and a are independent on H
while dim H ≥ 2. This is possible by invertibility and the freedom
to move y. Hence restricting a to the next kernel keeps it nonzero.
All adjustments can stay inside the open positivity margin.

The new coefficient b·y can still vary in an interval while all
previous values stay fixed. On H the meter is G0 y + a(b·y).
To finish with only d−1 probes every one would have to lie in H
and read zero, by the unused-direction argument. Probes identically
zero over that interval within H span at most d−2 dimensions.
At the first probe that could distinguish coefficients choose a small
compatible rational value making its reply nonzero. Probes outside H
already preclude the cheap bill. This online construction extends to
one fixed M and b since each new command and reply is independent of
the preceding ones. It forces d probes at every step. Direct full
measurement attains the sum. No assertion about stochastic risk,
noisy meters or reversible retries follows.

[Lean](Keel.lean) and [FormalGen](keel_proof.py) checked five local
results covering projection, cancellation, the last pair, avoidance
of two simultaneous pilot zeros and the one-token bill recurrence.
Changing the second kernel to the first failed the statement lock.
The rank completion, adaptive lower bounds, code and counts are outside Lean.

## Costs and losses

| Policy | Within budget of 68 | Completed with excess allowed | Reads | Launch attempts | Log bytes |
|---|---:|---:|---:|---:|---:|
| Live | 68 | 68 | 842 | 338 | 92,108 |
| Full calibration until rank reached | 55 | 68 | 910 | 338 | 78,443 |
| Forget every discrepancy | 58 | 68 | 1,008 | 338 | 123,868 |
| Direct cold | 41 | 68 | 1,097 | 338 | 88,710 |
| Trust inherited frame | 13 | 13 | 0 | 194 | 11,005 |

All 60 intended random positive cases passed. One of twelve intended
random violations actually had rank one and belongs in the 68 alongside
seven shear controls. Ten of eleven genuine random rank violations
caused live collisions. The two-dimensional exception and global doubling
both survived. Doubling changes numerical rank of the discrepancy to
eight while preserving every permission. Across all 80 live trials
there were 936 reads, 381 attempts and 70 successes. Direct cold
completed all 80 for 1,300 reads and 400 attempts, exceeding 38 budgets.

Restoring the twelve paid Quay packets took 98,184 bytes in total
and 0.300 CPU seconds including reconstructing their equations.
The source calibrations cost 308 readings across 12 lines, already
paid in Quay, shared across the returning arms. Each trial starts from
that line's restored frame, with no leakage from other test devices.
Live transport added 455,388 bytes in promise, 506,756 over all trials,
2,035 peak. Full-panel CPU seconds on record were live 0.236 including
0.079 transport, calibration 0.120, erase 0.174, cold 0.104, trust 0.030,
independent checks 0.153 and quiet twins 0.128. Record process total
1.282 seconds, peak RSS 420,704 KiB. Post-run analysis separately took
0.230 CPU seconds. Descriptive only. Fewer readings cost more compute.

## Where autonomy ends

Across 17 devices, 55 next launches could fail under an extra hidden
direction with **identical paid prefixes**, including six in one life.
The post-run checker adds a small outer product annihilating the
current probes and all previous responses but changing the next
launch's interference. This directly locates decisions relying on
the supplied rank ceiling. These are separate counterfactuals.

For every promised case at least one of erase and direct calibration
finished within budget. Neither by itself covered all cases. Selecting
the winner with hindsight is no executable policy. Live tied direct
calibration on reads 47 times and used fewer 21 times. We supplied the
rank language, trust ceiling, challenge rule and update algorithm.
The learner selected actual tests, witnessed changes and reused them.
**Strict autonomous invention chain remains zero.** Stop this panel.

A new mechanism should make the ceiling a consequence of something
the learner can do. For example, let it construct a restricted path
for interference and test whether its own wiring forces the unseen
part through a measurable small space. Remove that path, allow
replanning, and charge its construction. Repeating the same probes
cannot rule out the identical-prefix alternatives.

```sh
python3 -B -W error audit_keel.py check
python3 -B -W error keel_limits.py
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B keel_proof.py
```
