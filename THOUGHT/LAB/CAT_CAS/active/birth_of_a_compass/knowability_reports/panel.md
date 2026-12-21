# Panel | When is feedback worth paying for?

FRAME: readout
OFF-FRAME: target-blind Boolean calibration and a withheld response
CARRIER: catalytic_tape
REPRO: python3 -B audit_panel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, necessity of feedback before the next job
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim

Research-Gate: diagnostic exact decision bounds and a failed packing construction

[Goal](GROWTH_TEST.md) · [Frozen question](PANEL_TEST.md) · [Previous falsifier](fork.md)

**The next reading depends on the previous answer even when early
stopping is free.** A single opportunity to redirect the remaining
experiment is provably insufficient for optimal average cost in this
finite model. Two suffice. Buying all the transferable knowledge only
beats waiting from job 337 under the specified uniform mix.

## One device, no curriculum

One Boolean device has n switches. A pair of switches qualifies if no
square on those axes alternates like XOR or its inverse, at any setting
of the other switches. At least one pair qualifies. Call the full set P.
Calibration access expires. Each new controller shares some pair with
the original. Which pair can change every job. Before buying the one
withheld reading, predict exactly which answers remain possible given
the full calibration table and the other entries of that job.

We supplied this promise, the reasoning rules, a uniform small-world
prior and the objective. The learner chose locations, stopping and the
contents of P. The packet layout is fixed. It gets no job during
acquisition and no answers from the checker. This tests the value of
adaptive measurement. There is no demonstrated autonomous invention
or new verified capability chain here. A direct planner ties the learner.

## How to see the choice

After querying vertices 000 and 001, two branches remain unresolved.
When their answers are 0 and 0, the optimal third reading is 110 or
111. With answers 1 and 0, **both** of those choices become suboptimal.
Choose one of 010, 011, 100, 101 instead. Forcing the same next location
on the two branches adds at least four total reads across their worlds.

|Allowed changes of remaining order per path|Total over 238 tables|Mean reads|
|---|---:|---:|
|Read all eight|1904|8.000|
|Fixed, with free stopping|1628|6.840|
|One change, free stopping|1536|6.454|
|Two changes, free stopping|1508|6.336|
|Unrestricted adaptive|1508|6.336|

For each view s let L(s) count compatible full tables if they disagree
on P, zero otherwise. Optimal remaining aggregate cost is zero at
resolution, else L(s) plus the minimum sum of the two child costs.
Each table counts once regardless of how many pairs explain it.

The independent verifier enumerates raw completions. Given a remaining
order, read its first vertex and at each child choose the cheaper of
following the suffix at the same budget or picking a new order with
one fewer replacement. Minimize over initial orders. This covers every
interruption time including outcome-dependent ones. Randomization
cannot lower the minimum of deterministic costs. A separate sum of
live prefix masses across all 40,320 orders verifies the fixed result.
The two-change figure is the smallest worst-path allowance achieving
the mean optimum. The live unrestricted policy need not use that
particular implementation. Thirty-six tables still needed eight reads
on the live policy.

## Why these are the exact distinctions

A job permits bit b when P intersects the set of qualifying pairs after
inserting b. Conversely choose any pair p. Index vertices by the switches
turned on. Set the output to one at weight two or above except at p.
Hide the origin. Setting it to zero gives a monotone controller, so
every pair qualifies. Setting it to one changes only the origin squares.
Their two neighbors are zero. Every opposite corner except p is one.
Only p survives. The answer is therefore ambiguous exactly when p
belongs to P. **Every difference in P can be exposed by a single job
whose visible entries are identical.** Necessity concerns exact
possibility sets, with abstention allowed only for genuine ambiguity.

The learner flips colors by vertex parity. Alternating faces become
constant. For a candidate pair the squares tile the cube independently,
so a partial observation is extendible exactly when no completed square
is constant. To test whether p might still disappear, try completing
a face in a single color while preserving another viable pair q.
Only q-faces touching that face need checking. If none is forced constant,
fill the remaining q-faces independently. This gives a real rival world.
Any world losing p has exactly such a witness. With no rival, every
completion agrees on P. Otherwise read a missing corner and repeat.

The checker matched the possible pairs and stopping condition on all
6,561 ternary views including impossible ones. In 96 views with multiple
survivors the joint promise certified the answer despite a locally
unresolved face. All seven nonempty sets occurred. Only the pair set
passes to future jobs. A clean three-bit encoding would suffice here.
The actual validated .holo packets take 1,528 to 1,532 bytes each.

## Price of knowing

Uniform calibration table, then uniform compatible complete controller
and missing position conditional on that table. Both arms receive seven
entries at a cost of seven. Waiting uses all pairs and buys the eighth
only on ambiguity. Calibration spends 1508/238 additional readings once.
Each row groups identical cases by symmetry. Counts per set are per
calibration table. The checker memoizes by the seven distinct packets.

|Size of P|Tables|Jobs and holes per table|Waiting buys|Purchases saved|
|---|---:|---:|---:|---:|
|1|24|1568|1504|160|
|2|78|1840|1744|48|
|3|136|1904|1792|0|

All 440,096 weighted combinations matched direct two-completion checks.
Mean saving per job is 12633/670565 readings, about 0.01884. With H jobs
the expected net saving is H times this number minus 1508/238. The first
positive integer horizon is 337. This prices readings only. It assumes
access expires and identical unit costs. If access persists, a delayed
planner can always simulate the entire advance plan after disclosure.

**Additional bound from the counts.** Suppose even partial calibration is
allowed and each job is answered separately from that same transcript
with zero error. Through 162 jobs, no adaptive advance purchase can beat
waiting in expectation. Here is a way to try to falsify that claim.

If any policy wins, fix its randomness and first vertex. Complementing
all values preserves the prior, labels and prices. Copy the better
conditional continuation to both first outcomes by that symmetry.
Both must continue for at least a second reading since one reveals no
exclusion. The 136 all-pair tables therefore cost at least two each.
Eliminating a pair requires four observed corners, and eliminating two
requires at least six since different faces overlap in at most two.
An incomplete packet can only widen the possible answers.

At horizon 162, on a two-pair table the optimistic net bound is
162 × 48/1840 − 4, which exceeds the return from learning nothing.
On a singleton table it is 162 × 160/1568 − 6. Keeping two candidates
there can save at most 48 of the 1568 jobs since they are a subset
of the compatible jobs for those two candidates. Even at cost four
that return is lower. Summing the optimistic bounds gives at most
162 × (24 × 160/1568 + 78 × 48/1840) − 728 < 0. Smaller horizons can
only reduce savings. This leaves 163 through 336 open for partial
acquisition. This argument assumes separate jobs with no later
calibration access or reuse of previous job data.

## Larger checks and a failed construction

|Switches|Learner|Numeric with same stopping|Full scan|Learner face checks|
|---|---:|---:|---:|---:|
|4|86|92|96|2375|
|6|367|376|384|78031|
|8|1240|1345|1536|1617302|

All 18 stress tables and their separating jobs agreed with full data.
The large rule selects the first rival without solving the small
planning recurrence. Numeric is a control, with no optimality claim.
The eight-switch constant table still used 254 of 256 entries. The
exhaustive planner does not scale by this evidence.

**Failed certificate.** The separate 16-switch packing check stopped
the first measurement run before archival. The proposed construction
planted isolated zero diagonals while forbidding cross distances zero
and two. Mask 6 had zeros at 56 and 62, but mask 9 also put a zero at
60. That third zero spoiled the alternating square. The first singleton
test left fourteen extra pairs. The other packing cases were not run.
The archive replay requires this exact failure. No learner, decisions,
prices, cases or packing algorithm changed. An earlier import collision
was fixed before any measurements.

A separate mathematical repair is to exclude distances **one** as well
as zero and two between different anchors. For m = n(n−1)/2 masks each
previous diagonal forbids at most 4(1+n+m) choices of the next starting
point by the union bound over its two endpoints and the two new ones.
At n=16, 4 × 119 × 137 = 65,212 < 65,536. For larger n the bound grows
by a factor below 1.2² per step since the two factors m−1 and 1+n+m
increase by n and n+1 respectively, each below a fifth of its base. Place all diagonals
then keep zeros only on those for excluded pairs. Every remaining
distance-two zero pair comes from one label and has two clear side
vertices. Thus every nonempty P is realizable on a single device at
these sizes. Distinguishing 2^m − 1 states requires m fixed-width bits.
This is a counting proof. The failed implementation does not verify it.

## Reproduce

[Plan](PANEL_TEST.md) at 17415365c · [Learner](panel.py) and
[checker](panel_check.py) at fe752ae81 · [Driver](audit_panel.py) with
failure capture · [Evidence](panel_stream.json) · [Final packet](panel.holo)

```sh
python3 -B -W error audit_panel.py check
"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B panel_proof.py
```

One archive replay used about 2.69 process CPU seconds inside the driver
and 122,156 KiB peak RSS. Planning took 0.067 s, acquisition including
packet round trips 0.060 s, schedule checking 1.055 s, the census 0.051 s,
job checks 0.185 s, stress 0.813 s, failed packing 0.455 s and archive
0.003 s. Interpreter startup, Lean and hooks are separate. Each physical
read here is a software XOR loan restored before returning. Enumerating
hypothetical worlds is charged in CPU and space, never as sensor access.
[FormalGen](panel_proof.py) rejected a weakened statement and checked
[five Lean lemmas](Panel.lean) about singleton probes, sufficiency,
memory, stopping and diagonal isolation given its hypotheses. The cube
constructions, counting argument, cost recurrence and code remain
separate from the Lean proofs.

**Decision.** Close this diagnostic. Keep the distinction between learning
a complete representation and learning when it pays. A stronger next
test would ask the learner to infer the future value of information from
consequences when the useful distinctions change, with a direct planner
and waiting both available. No further tuning on these cases.
