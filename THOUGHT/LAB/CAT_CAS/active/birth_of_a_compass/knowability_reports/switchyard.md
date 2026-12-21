# The experiment that breaks an old control can reveal its prerequisite

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_switchyard.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive synthesis of controls and calibration experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim

Research-Gate: diagnostic constructive proof, failed full control and a post-score alternative

[Goal](GROWTH_TEST.md) · [Plan](SWITCHYARD_TEST.md) ce20d3363 ·
[Learner](switchyard.py) and [grader](audit_switchyard.py) 6e81ab1e3 ·
[All 48 records](switchyard_stream.jsonl) · [Proof and falsifiers](switchyard_limits.py).

Run `python3 -B audit_switchyard.py check` and `python3 -B switchyard_limits.py`
here with NumPy and assertions enabled. The first regenerates the ledger
byte for byte. The second verifies separate consequences of the recorded
measurements. No changes to the scored learner or cases after sealing.

**Zero complete boards out of 48.** The learner did create 245 controls
that worked everywhere it certified them. Its longest verified dependency
was three links. On the 24 ordered boards I could derive full control
after scoring from the *direct walk's* measurements. The main learner
lacked both a way to reorder its commitments and much of that evidence.

## One board and one external request

From zero, calibrate once. Afterward the register starts in an arbitrary
unknown setting. Change it by any requested mask without reading it.
The calibration sensor exposes the whole n-bit register after each
primitive. Each excursion is undone and restoration checked. This is
stronger access than a terminal lamp. See the [paid sensor comparison](../../../../_refactor/handoffs/KBQA-20261221042343.md).
There is one learner per board, continuous from the first measurement
to deployment. No hints between steps or memory across boards.

I supplied the binary representation, degree bound, reversible pulse
grammar, subspace extension, shift solver and preservation test. The
learner received no pulse tables, direction masks, ordering or examples.
Each switch either adds its own unknown fixed mask by XOR or does
nothing. Its firing predicate is quadratic or simpler in the displayed
bits and invariant under adding its mask. The scored boards have zero,
one or two hidden inputs per switch, arbitrary essential truth tables,
an unknown linear mixing of coordinates and shuffled pulse names.

## A strictly verified chain with a limited scope

On board 36 the sequence **2 → 3 → 7 → 5** passes three checks at
each link. Banning the parent primitive while allowing every other
pulse makes the child incapable of firing from zero. Deleting that
parent's occurrences from the actual child word breaks the promised
translation. The parent controller was installed before the first
observed firing of the child.

| Pulse | First firing at read | Installed at read | Pulses in new word | Guaranteed starts at installation |
|---|---:|---:|---:|---:|
| 2 | 7 | 15 | 1 | 4 |
| 3 | 25 | 54 | 4 | 8 |
| 7 | 471 | 707 | 24 | 32 |
| 5 | 2,613 | 4,512 | 50 | 128 |

For example, pulse 3 alone may do nothing. The learner chose
3, 2, 3, 2. The two attempts at 3 see opposite conditions and
exactly one fires. The two 2s restore the borrowed setting.
Banning 2 leaves eight reachable states, banning 3 leaves sixteen
and banning 7 leaves 1,024, compared with all 4,096 normally.
The independent verifier explored the entire reachable graph for
each ban. Replacing the then-invisible child by a dead switch gives
an identical transcript under the ban. A fixed prior cannot infer
whether that capability exists in this contract.

The final eight controls on board 36 were correct on a span of 256
settings. The last member of the chain worked on just 2,048 of
4,096 total starts. A direct walk witnessed every pulse and fit every
transition after 1,878 readings. The Compass took 20,706. The physical
dependency is real, but the particular route for learning it is optional.
The longest paths using reachability alone, adding word deletion, then
adding timing all had three links. The timed maxima by board were zero
on 20 boards, one on 24, two on three, and three on one. There is no
chain on a fully solved board.

## Why the local certificates hold

Let W be the current span of available translations and v a new
displacement. A quadratic over W is fixed by evaluating it at zero,
the basis vectors and pairwise sums. For a candidate pulse with
predicate g, the planner solves for shifts t in W such that

    XOR over selected t of g(x + t) = 1   for every x in W.

The column for a proposed shift is itself quadratic in t at each
fixed x, so shifts of basis weight at most two span all columns.
If g is nonzero, take a highest-degree monomial. Summing over all
subsets of its variables differentiates it to one and cancels every
other monomial. The learner uses elimination to choose the shifts.
It executes a translation, fires the pulse and reverses the translation
for each selected term.

The old words must also work on W+v. To check this the learner reaches
one firing witness on the far side and tries each old basis word there.
For every old primitive the difference between its displacement at x
and at x+v is affine in x. Checking zero difference at the resulting
affine basis proves it throughout W. Every old word therefore acts on
both sides identically up to v. Invariance of g under v makes the
new word work on both sides as well. This is a sufficient condition
for extending the library. It is too strong as a rule for deciding
what effects can eventually be controlled.

All 33,880 final in-scope start and word pairs passed, including 18,523
pairs on starts never visited in calibration. The verifier separately
checked the smaller installation domains, every possible requested mask
from zero inside the span and refusal outside it. Composition works from
every in-scope start since each word translates within that same span.
Only 17 of 245 words happened to work on the entire ambient register.
Only 24 of 432 raw primitives were unconditional nonzero translations.
A cubic counterexample agrees with the four-bit constant board on the
entire 84-reading transcript. Suppress the fourth toggle only when
the first three bits are set. The learner announces full control and
then fails to move 7 to 15. The degree promise is material.

## What blocked expansion

| Regime | Controls acquired / requested | All settings reachable | Direct full fit | Compass reads | Walk reads |
|---|---:|---:|---:|---:|---:|
| Ordered, 24 | 131 / 216 | 24 | 24 | 53,069 | 21,095 |
| Unrestricted, 24 | 114 / 216 | 13 | 19 | 28,519 | 519,966 |

All 48 stopped on the preservation rule or missing firings, with
107 final candidates changing an earlier primitive, one breaking an
earlier word and 79 silent throughout the current span. None exhausted
the pulse budget. On 14 ordered boards the rule even excluded a raw
unconditional translation. Across boards, 66,703 reachable settings
were outside the certified spans. The 11 boards with inaccessible
settings cannot support every translation, since starting at zero
is included in the request. Reachability alone leaves the remaining
13 unrestricted boards unresolved for open-loop control.

The smallest obstruction is two switches. A flips the first bit only
when the second bit is clear. B flips the second unconditionally.
Install A first and B violates the old prediction. Install B first and
A,B,A,B flips the first bit from either setting. Both orders see the
same device. The failed preservation check is evidence that A depends
on B. It should challenge the order in which the controller was built.

## After scoring, what information was actually present?

The calibration streams are different. Even granting the Compass every
true mask v, the recorded inputs for **430 of 432** primitive tables
admit another response law. Project x along v by clearing a pivot bit
using v. In n−1 remaining coordinates an invariant quadratic has
1+n(n−1)/2 free coefficients. If measured rows lack full rank, a
nonzero quadratic vanishes on every one of them. Adding it to the
guard preserves involution and every paid transition, yet changes some
other transition. This proves table ambiguity. It does not imply that
the desired control requires a unique table.

The random walk instead interpolated complete response functions for
43 boards. The frozen compiler working offline reproduced the exact
same partial steps on all 43. For my separate proof, subtract the
identity to recover each displacement function D_i. The sole nonzero
value gives v_i. Draw j → i when some x satisfies

    D_i(x + v_j) ≠ D_i(x).

This relation is unchanged by invertible linear recoding apart from
renaming the directions. On all 24 ordered cases it was acyclic.
For these measured functions each pulse has at most two parents.
Proceed from sources. An unconditional pulse is ready. For a linear
guard, pulse, parent translation, pulse, parent translation always
performs the desired displacement. For a quadratic use the same
difference a second time along the other parent. The mixed difference
is one. Every parent control restores its borrowed bits in the
complete sequence. This is a proof by induction using the measured
functions. The raw simulator independently checked the resulting
words at every setting. The longest was 1,180 pulses, below 4,096.
One use of each basis word cost 13,980 pulses in total. This proof
works on those records without extra calibration. It is my construction,
not a scored learner success. The other 19 fully fitted graphs retained
cycles. The proof does not decide their controllability.

## Costs and stopping decision

Each read is an n-bit observation after a forward pulse. Including undo,
the learner spent 163,176 calibration moves and the walk spent 1,082,122.
Five walk trials spent the full 100,000 forward pulses apiece without
a complete fit. On the 43 fitted boards the walk used 41,061 reads
against 77,970 for the Compass and cost no more on 21 individual boards.
It witnessed all switches firing on 46 boards, 43 by matched cost.
A full fit or a firing alone is insufficient for deployment.

One use of every installed word cost 1,564 forward pulses across all
boards and 1,494 on the fitted subset, identical there for the offline
compiler. The largest partial library had 440 stored pulse symbols,
the longest word 300. Peak learner transition cache was 1,000 directed
entries, peak excursion 351 pulse positions. The walk used up to
948 independent polynomial rows plus feature cache and up to 100,000
positions of undo history. These are logical counts, excluding Python
object overhead. The audited record took 2.20 s elapsed, 2.18 s CPU
including 0.073 s learner, 1.37 s walk with offline synthesis and
verification, and 0.38 s main audit. Replay took 2.23 s elapsed,
2.22 s CPU. Process peak RSS was 420,704 and 37,924 KiB respectively.
The separate proof script is additional offline work. No speed claim.

Stop this preserve-everything mechanism. The next open question is
whether an observer can use changes it detects in its own successful
controls to revise which discoveries depend on which others, without
being handed an ordering, the hidden graph or a stage boundary. A
full-fit walk with dependency inference is now a necessary comparison.
