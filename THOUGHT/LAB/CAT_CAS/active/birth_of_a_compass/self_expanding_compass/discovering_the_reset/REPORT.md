# Reader 76 · When a shared reset follows from the question

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register

**The Compass rediscovered the shared reset while trying to tell two
instruments apart.** It found one for 48 of 72 pairs. In 36 successes
every port occurs at least twice. The [previous single-use rule](../finding_the_reference/REPORT.md)
cannot handle them. A separate check found a mathematical obstruction
for each of the other 24.

The strongest finding came from inspecting the programs afterward.
In this three-reading game, any successful pair of follow-up
measurements must act as a shared reset when the predictions agree.
That observation gives a direct construction and a minimum cost.
It also says exactly which demand we can relax to learn something
when there is no reset.

## One example from the blind run

The two mechanisms in panel 12, counting from zero, were

    F(a,b) = b b a a a
    G(a,b) = b a a b a

The learner inferred these products from repeat patterns in anonymous
readings. It chose to send the predicted command y through the first
port and its inverse through the second. Both instruments then return y.
There are three forward copies and two backward copies. Powers of one
element cancel in any group, even when arbitrary commands do not commute.

For an ordinary trial the receiver can execute the two predicted command
strings P and Q. It does not know the names of their physical effects.
It generated one follow-up for P and one for Q. The original reading
matches the follow-up of the true source. If both match, this trial
leaves the two explanations alive. The reader can try its next question.

Another panel, with counts two and five, gave the route (−2,1).
Two copies of −2 plus five copies of 1 give 1. No single-use port,
preselected reset vector or worked example was sent to the learner.

## What the learner received

I froze the [protocol](protocol.md), [receiver](reader76.py), generators
and grader at `ca8b898b0`. Two reference instruments supplied 96 readings
each under the same random settings on permutations of five elements.
Input operations were known at calibration. Each reference used its own
anonymous output labels. The permitted model class was positive products
of up to ten port uses, with two to four ports.

Reader 75's relation groups rows with equal readings. I supplied a
way to exploit this relation in a larger search. For a candidate product
split into L and R, a repeated response at x and y implies

    L(y)⁻¹ L(x) = R(y) R(x)⁻¹.

The receiver indexed partial programs by this quantity and checked each
survivor on the entire partition. Across 144 source instances it built
46,760 partial programs and tested 200 full candidates out of 27,476,944
grammar entries summed across instances. It uniquely recovered all
144 programs, including repeats. There were 129 distinct words. Both
row reversal and fresh output names preserved all fits. Literal label
comparison recovered zero. Each of 24 sources shown only one repeated
input left multiple fits.

The learner ranked initial experiments by disagreement on the
calibration examples. Each port takes identity or either of two
unlabelled buttons. Each of two additional settings permits up to
three edits. One edit appends either predicted string or its inverse
to any port. The two strings can mix. This command interface and
the identity operation are supplied.

I specified a three-way goal. Given the equality pattern of three
answers, distinguish source zero, source one and equal predictions.
The learner simulated every possible prediction pair on clocks of
sizes 2, 3, 5 and 7 for each source. It merged edits with identical
additive effects, chose a shortest separating pair and learned what
each observed pattern means. The code does not score resets, check
multiplicities for one, use the grader or receive target feedback.
Two agents could have the same physical action table with unrelated
alphabets. Within a trial the alphabet must be fixed and injective.

## Frozen scores

| Planner | Plans | Plans with no misses | Correct triples | Unrecognized | Wrong |
|---|---:|---:|---:|---:|---:|
| Three edits, four clocks | 48 | 48 | 62,208 | 0 | 0 |
| One edit, four clocks | 12 | 12 | 22,464 | 0 | 0 |
| Three edits, clock 2 only | 64 | 8 | 36,553 | 36,872 | 2,607 |

The denominators differ because a refusal yields no plan. A triple is
one initial reading and two generated settings in one physical world.
The [grader](score76.py) evaluated both possible sources and all legal
initial choices, including choices after the policy could have stopped.
The primary plan passed 31,104 triples on signed permutations of four
axes, 15,552 on ordinary permutations of four elements, 10,368 on the
11-clock and 5,184 with a signed button and its square.

Of the 1,152 accepted deployments, 833 had some initial choice where
the two predictions differed. The learned ranking found one immediately
on **805**, compared with **737** for alternating buttons. Trying the
ranked menu to first disagreement or exhaustion gave 1,666 correct
source identifications across the two hidden sources, and 638 correct
menu-wide ties. It used 57,378 readings in total. These finite menus do
not exhaust every possible composition. The first choice has room to
improve, and a tie can cost the entire menu.

The seed was new. The [census](census76.py) found two exact program
pairs repeated from the pilot on fresh observations. Removing those
leaves 47 accepted pairs and 61,776 correct triples. Removing every
pilot pair up to renaming ports and swapping sources leaves 68 pairs,
45 accepted and 60,912 correct triples. There were 69 distinct pair
shapes overall. These are structured tests with shared mechanisms.
Treating individual readings as independent discoveries would inflate
the result.

The [single-error check](tests76.py) is a separate analyst policy.
Read each setting twice until a mismatch. Repeat that setting once
and take the majority. A real mismatch spends the only fault, so later
settings need one read each. All 95 clean or corrupted branches across
the five equality patterns restored the right pattern using five to
seven readings. This assumes stable repeated settings. It does not
protect a corrupted calibration, a wrong model or a changing alphabet.

## Why the reset appears

I derived this argument after the primary results. Assume a fixed pair
of follow-up programs from the stated grammar. They must work for
**all** prediction pairs on each training clock. This requirement is
stronger than separating the physically reachable prediction pairs on
one device.

On a prime clock, let the two predictions be p and q. Fix either
candidate law. Write the three readings before renaming as X, Y, Z.
The two differences

    D(p,q) = (Y − X, Z − X)

are a linear map from a two-dimensional space over the prime field to
itself. This follows because the programs concatenate or invert
commands, and clocks add. All observable equalities are determined by D.
In particular, zero means complete agreement. The same decoder sees
both possible laws.

1. D must omit some output. The decoder has to recognize the rival
   law on some disagreement. The fixed law can never produce that
   answer.
2. A missing output forces a collision since domain and range have
   the same finite size. Subtract the colliding inputs. There is a
   nonzero input with D equal to zero.
3. This input must have p = q. Otherwise the decoder would confuse
   disagreement with the all-zero trial. Multiples of this nonzero
   point give the whole diagonal because the clock is prime.
4. Therefore on **every** input (y,y), both follow-ups return y.
   Repeat the argument for the other possible law.

Set both prediction symbols to a common command y. Each port now
receives a signed power of y. The counts of port uses for the two
laws form rows of a matrix A. For either follow-up, let k be its
vector of signed powers. The diagonal result forces both components
of A k to equal 1 modulo 2, 3, 5 and 7. Their absolute values are at
most 30, from ten port uses and three edits. In this range 1 is the
only possible integer. Each follow-up consequently contains a
universal shared reset, even if it mixes the two distinct predictions
when they disagree.

[Forced.lean](Forced.lean) proves the finite collision step, the
diagonal implication under subtraction, scaling and decoder hypotheses,
the four prime clock properties and the bounded integer lift. The
connection between this grammar and linear differences, and the
cost argument below, are mathematical deductions outside that file.

### From the invariant to a generator

Solve the small integer problem

    A k = (1,1)           minimize the sum of absolute entries of k.

Call the minimum d. Each follow-up must cost at least d by the preceding
argument. Conversely apply a minimizing route to P and then to Q.
Only powers of one command are used at a time. This works in any group,
giving a minimum of **2d** when d is at most three. If d exceeds three
or there is no solution, the stated three-reading game cannot be won in
this grammar. This bound charges edits, not the underlying number of
primitive button presses.

The [direct constructor](dual76.py) indexes signed columns of A. It
looks for the final missing column after zero, one or two prior edits.
It matched all 72 decisions and minimum costs with 582 lookups. The
original planner checked 297,407 pairs of behaviors. Those two work
units are different. In [six alternating runs](time76.py) here, median
time for planning all 72 was 0.8272 ms for direct construction and
652.8183 ms for the frozen search. Both received the same fitted laws.
This local timing excludes learning, ranking, the tape, device calls
and scoring. The direct constructor is my follow-up. The frozen learner
did not discover the proof or rewrite its own planner.

### Trying to break the claim

For the primary pairs I independently enumerated shortest settings
for each clock effect, ignoring cancelled operations and the order of
edits on different ports. All 132 minimum-cost realizations directly
replayed both predictions. Among 504 representatives of more expensive
passing effect pairs, the extra signed-axis test found 169 with a wrong
answer and 115 more with an unseen pattern. Each representative uses
a shortest setting for its own effect. The sample does not count
arbitrarily padded instructions. A diagonal reset alone does not make
an arbitrary mixed program reliable away from agreement.

The [extended audit](profiles76.py) covers **all 1,035 unordered pairs**
of two-port count profiles with both counts positive and total length
at most ten. It checks additive effects. It does not claim fresh model
identification on all product orders. Exactly 125 admit a solution in
budget. At 109 the only optimal pair of effects is direct replay.
At 16 an alternative ties it. The other 910 admit no plan. This
refutes universal uniqueness of the direct pair. Every optimal pair
still satisfies the diagonal result. The direct constructor matched
every decision and minimum cost.

## What remains possible without a reset?

All 24 primary refusals have explicit stronger certificates. On a
clock of size 2, 3, 5 or 7 a linear combination of the two outputs
always vanishes while the same combination at (1,1) is nonzero.
Even arbitrary port settings could not produce that requested pair
on that clock. For example, counts (2,3) and (3,2) force the sum of
the outputs to vanish modulo 5. Two copies of 1 sum to 2.

I froze a [second question](contrast.md) at `a873ae598`. Reuse the
learned programs and choose a **one-sided test**. Can one law force
two settings to agree while the other might give different outputs?
The learner indexes free words after cancelling adjacent inverses.
A witnessed difference eliminates the law that guarantees equality.
Agreement leaves both alive. The new objective and cancellation
procedure were supplied after the primary run.

The [designer](side76.py) produced 42 directional tests across 23
of the 24 pairs. On new button draws it identified the correct
source at least once on 22 pairs. Across 1,152 cases it identified
**694**, declined 458 and made no wrong claims. It spent 5,046 raw
readings. Two button draws repeated a previous draw on that same
pair. Excluding both and their two possible sources leaves 690
identifications in 1,148 cases. Of the original 694 hits, 556 came
from unequal counts and 138 from equal counts.

The first-settings control had no guaranteed equality on any of the
42 directions. It therefore made zero identifications. That is a weak
control and gives no comparison against other optimized one-sided
designs. A refusal here need not mean no useful experiment exists.

## Verification and attribution

The [models](models76.holo), [plans](plans76.holo) and [scores](scores76.holo)
replayed byte for byte in a second process. Recording took 99.62 s and
replaying 81.11 s including startup. The inherited EIGEN_BUDDY register
encoded the new inferred words as 388 references to 73 distinct
reversible pages. The run charged 81 page reads, 3,716 weight queries
and 82,296 protected readings. Register bytes and the inherited
behavioral check were restored. The programs are learned in software.
The reversible pages store and recover them.

FormalGen verified nine locked Lean statements in
[Instrument.lean](Instrument.lean) and [Forced.lean](Forced.lean)
and rejected a statement change for each. The Python and deployments
are outside those certificates. I used `/delegate` with
`opencode-go/deepseek-v4.1-flash` for four explorations, four proposals
and three reviews. I corrected the proposed prefix index to use two
different products, tested short words directly, and separated the
anonymous raw-error problem from erasure and known-label analyses.
The concern about composing noncommuting operations motivated the
independent transfer audit. Only the receiver designed the specific
routing plans from calibration. I supplied the grammar, scoring,
model search and experiment design algorithms and derived the theorem.

Run here with AGS Python, Lean 4.35.0 and managed disk-backed scratch.

```sh
python -B tests76.py
python -B run76.py check
python -B audit76.py
python -B proof76.py
python -B contrast76.py check
python -B census76.py
python -B forced76.py
python -B dual76.py
python -B profiles76.py
python -B time76.py
```

**Next question.** Can the Compass notice that its universal
requirement is stronger than the task and generate the weaker
experiment itself? Hide which trials admit a reset. Charge for
unnecessary probes and require an explicit ambiguity witness before
claiming that no allowed experiment could help.

carrier: catalytic_tape
geometry: learn which interventions separate the partitions of competing predictions
tape-native loop: reopen the parent, install inferred programs, recover them from reversible weight deltas and verify restoration
repro: python -B run76.py check
hardware dependency: none
