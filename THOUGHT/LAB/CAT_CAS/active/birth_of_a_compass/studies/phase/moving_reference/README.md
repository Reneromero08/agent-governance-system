# What the Compass can recover when zero moves

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums

**A reading that is redundant for prediction can protect the definition
of zero.** Across these twelve simulated instruments, keeping the mixed
readings increased the worst-case tolerance from **two to seven swaps
per command tray**. At eight, even an unlimited sequence of ordinary
probes can leave two different joint answers. The Compass can detect
exactly when this happens. A single additional binary test resolves
the pair if the two preparations can be added faithfully.

[Eight-swap results](boundary.json) · [Voting costs](votes.json) ·
[Sharp limits](radius.json) · [Unrestricted changes](families.json) ·
[Lean source](Reference.lean) · [FormalGen receipt](verification.json)

## The experiment in one example

A current reset R and a task D are both displaced from the old zero.
A command that hits on R can compare D with R. If both have moved
together it still sees agreement. That tells us nothing by itself
about whether either is at the old zero.

Consider a tray of size 64 with an old hit at 1. Exchanging the odd
labels in pairs 1 with 33, 3 with 35, and so on gives 16 swaps. Pick
eight of those swaps in one world and the other eight in a second
world. The two resulting command maps differ by multiplication by
33 modulo 64. Every even effect stays fixed. Every odd effect moves
by 32. If the first task is at 0 and the second at 32 modulo 64, the two hit
targets are 1 and 33. Every command sum that hits one hits the other.
Moving the reset by the same rule preserves that entire transcript
too. The tasks disagree on divisibility by 64.

Now give the instrument an input whose displacement is R+D. Pick one
command that hits on R today and ask it once on the sum. The pulse
hits exactly when D is zero modulo 64. This is the additional bit.
The ordinary search on R is still charged. Faithful composition is
an additional experimental capability with no assigned preparation
cost here.

## Results at eight swaps

The [boundary protocol](BOUNDARY.md) required the family of compatible
row pairs before any access to the sum. The observer got the exact
family in **552/552** trials. With only the ordinary inputs it resolved
408 and kept two alternatives in each remaining trial.

| Condition | Trials | Unique | Two choices | Correct after optional test |
| --- | ---: | ---: | ---: | ---: |
| Uniform, rich, or multiples of 32, random swaps | 288 | 288 | 0 | 288 |
| Deliberately tied votes with other swap patterns | 96 | 96 | 0 | 96 |
| Two wirings with identical logical answers | 24 | 24 | 0 | 24 |
| Previous indistinguishable worlds | 24 | 0 | 24 | 24 |
| New pairs with one disputed input | 48 | 0 | 48 | 48 |
| New pairs with both disputed | 72 | 0 | 72 | 72 |

Every ambiguous case was constructed. The 144/552 fraction reflects the
chosen test mix. In the last row both inputs can change
together. Keeping the two possibilities coupled takes one bit. Letting
each vary independently would invent two other possibilities.

The eight-swap run used 4,204,706 ordinary deployment pulses, 144 on
the sum, and another 144 in a separate control. Initial calibration and
archives used 20,723,511 pulses over the two sets of twelve devices.
An undisclosed displacement of 32 in the composed preparation reversed
**all 144** decisions. This is a precise dependence on the new operation.
An untrusted sum cannot serve as a universal reference.

## What is measured

The inputs are the [twelve cap-two sources](../../inquiry/selective_resolution/faults.json)
from the [earlier pulse setup](../../instruments/blind_refinement/README.md). A device
starts with one anonymous tray per width 2 through 97. Its live widths
are those where the first term a of the primitive sum a+b=c is invertible.
Each of the twelve panels has 62 to 96 live bits. Define z = -b/a modulo
the common period L. A local command has an unknown effect e(j) on its
tray, a permutation of all residues. A word hits on input X when

```text
b + a (X + sum e(j)) = 0 mod m
        sum e(j)   = z - X mod m
```

The output requested for X is the **original logical row** of divisibility
bits [m divides X] under the learned private bit flips. A row can identify
many displacements. Recovering one does not identify the integer X.

The observer trains on the old zero, purchasing an anchor and a cyclic
step, carrying signed bits on the restored tape and learning their
implications and Boolean gates. It can retain the measured cycles. Local
services use their tray size. The central observer sees learned groups,
the old bit orientation, and purchased local reports. Deployments use
fixed wiring across both inputs and every repetition in a trial. One
pulse means one command, including every repeated prefix. [The harness](lab.py)
replays local purchases. The evaluator keeps arithmetic truth and physical
wiring separate from the decision rules.

## Unrestricted changes

In the [first experiment](PROTOCOL.md), the [previous controller](../calibration_drift/README.md)
repaired a command by finding a hit on reset. The answer was correct
for D-R in all 1,152 cases. With reset fixed at zero it also got the
absolute task right in 384/384. With reset moved it got just 6/384
absolute tasks in each arm. It replaced 7,596 anchors even in the
unchanged wiring arm.

The [family observer](observer.py) found zero errors on the definite
bits and the relative rows. In each moving arm it fixed 13,749 reset
bits and 14,106 task bits out of 33,600 each. No entire absolute row
was forced under unrestricted rewiring. The lower median joint family
contained 12,397,455,648 distinct row pairs. In all 384 pairs of moving
trials, the two wiring conditions gave identical families. In every
case the product of marginal counts was too large. This is a more
expensive question. The moving, shuffled arm took 26,153,518 pulses
for the family versus 245,492 for the previous controller.

Why is the family exact? On a maximal prime-power tray, an arbitrary
full-cycle command sets the unit of measurement. In those coordinates
the new hits are qR and qD. The remembered old hit z0 is known up to
a unit multiplier v. The observer carries the depths of

```text
(v z0 - qR, v z0 - qD)
```

using the **same** v for both. Their difference is independent of v.
Every surviving component choice can be realized. Changing all effects
by a unit U and each input to z + U(X-z) multiplies the hit residual by
U. All words on all trays give identical bits. Choose U independently
on each maximal prime power to implement the local change of units.
The Chinese remainder theorem combines them into one unit modulo L.
This works on mixed trays too. The learned conjunctions give the
remaining bits. [The independent evaluator](oracle.py) enumerates
physical alternatives, realizes extrema and checks reflected worlds.

Pairs and triples also characterize the ambiguity of a complete tray.
For any effects x,y choose a completing command t such that x+y+t
hits. Both the pair (x+y,t) and the triple (x,y,t) must still hit under
a relabeling f. Cancelling the common t forces f(x+y)=f(x)+f(y).
A bijective additive map on a finite cyclic tray is multiplication by
a unit. Pairs alone can fail. At width four, swapping 2 and 3 preserves
the singles and pairs for target 1. The word (1,1,3) distinguishes them.

## Why the guarantee jumps from two to seven

The [swap protocol](SWAPS.md) bounds the minimum number of transpositions
per tray from its own original permutation. Every tray may change. A
command can take part in more than one swap. Before and after the change,
[the chart procedure](align.py) walks one generator step at a time using
completing pairs and triples.

A mixed tray of size m can testify about a level P dividing m. The
archived cycle reveals this implication by comparison to the original
positive bits over a complete sweep. Let delta be the least transposition
distance of any multiplication by a unit that moves z modulo P. Two
alignments each within s swaps of the old chart differ by at most 2s
swaps. Thus if 2s is smaller than delta, they agree on every level up
to P. Units that fix z there preserve the divisibility answers even
when their command maps disagree. Choose the strongest witness for each
maximal level.

| Allowed trays at deployment | Smallest finite delta | Safe swaps | Indistinguishable at | Limiting widths |
| --- | ---: | ---: | ---: | --- |
| Essential prime powers | 5 or 6 | 2 | 3 | 11 or 13 |
| Full, including mixed | 16 | 7 | 8 | 64 |

For example, a mixed width of 88 can protect 11. No larger multiple of
64 occurs on this panel. Every other selected maximal level in the Full
run has finite distance at least 24 or is fixed by every unit.
[The rival-world generator](counterpart.py) explicitly splits a shortest
path halfway on every allowed tray and changes both inputs with a single
common unit. It achieves the upper bound in all 24 device and inventory
combinations. The chart controller got 144/144 row pairs at or below
the limit per inventory and withheld both rows in all 24 beyond-limit
worlds per inventory.

## Cheaper questions

The [voting protocol](VOTES.md) keeps the old charts. It avoids acquiring
the new charts by measuring the predicates directly. For P=m test an
old word summing to z. For a lower level let k=m/P and buy a single
current hit j with effect q=z-X. Append a word with old sum -kz to
k+1 copies of j. If the suffix is unchanged it hits exactly when

```text
(k+1)q - kz = q (mod m)    iff    kX = 0 (mod m)    iff    P divides X.
```

When kz vanishes the prefix alone suffices. Its validity depends on the
observed current hit, even when j moved. Otherwise the observer prepares
4s+1 suffixes with disjoint label sets. At most 2s can touch a changed
label. The first 2s+1 matching replies settle the question. [The planner](votes.py)
minimizes worst-case pulses over level orderings given these tests.

| Deployment at own limit, 48 pairs | Prior chart pulses | Vote pulses | Reduction factor | Factor with setup |
| --- | ---: | ---: | ---: | ---: |
| Essential, two swaps | 11,182,233 | 67,187 | 166.4 | 2.06 |
| Full, seven swaps | 21,249,569 | 305,251 | 69.6 | 2.96 |

Both methods paid the same 10,370,790 setup pulses across twelve devices,
including 1,997,531 for discovery and 8,373,259 for the archive.
The anchor count is a subset of discovery. Each inventory used the
same complete training archive. This comparison measures command
purchases and excludes CPU time. The [vote trials](vote_trials.py)
got 252/252 pairs per inventory across the in-bound conditions. In
each Full targeted attack, the first 14 votes were wrong and the final
15 were correct. Claiming a false safe bound for the earlier twins
gave 13/24 errors for Essential and 12/24 for Full. An honest budget
beyond its design limit made that version abstain before any purchase.

## Which ties are real?

At eight swaps all selected levels except the last one at 64 admit
the same disjoint certificate. On that tray z is odd. After passing
32 the new target q must be z or z+32 modulo 64. Each of the 32 old
odd effects x provides one test by repeating its label z/x times.
The repeat count is odd and invertible. At most 16 labels have moved,
so 17 equal replies decide.

At 16 hits and 16 misses, try the missed labels again with repeat
count increased by 32 modulo 64. If q were z+32, every original hit
would have required a moved label. All misses would be untouched and
would pass the retest. One failure therefore forces q=z.

If every retest hits, each odd label now represents x or x+32.
Exactly 16 have changed, exhausting the budget. The permutation must
exchange eight entire pairs. Multiplication by 33 exchanges the other
eight instead. It fixes every even effect and is the identity modulo
32. Lift it as the identity on all odd prime powers to preserve all
other trays. When both inputs pass 32, the same single command hitting
both tells us whether they select equal top bits. Thus two choices
remain jointly. Without composition neither can be ruled out.

[The observer](edge.py) uses that rule. [The evaluator](boundary.py)
separately enumerates feasible local unit changes, intersects projected
readings on every relevant multiple and constructs full-panel witnesses
for all surviving answers. This last check matters. An early evaluation
using just each prime power admitted candidate changes excluded by
mixed trays and failed the full-panel witness check.

For any disputed displacement D, the command x found on the other
input R satisfies m dividing b+(R+x)a. On R+D the new expression
differs by Da. Invertibility of a makes this precisely a test of D
modulo m. This explains both the selecting bit and the offset control.

## Verification and scope

Run in this directory using the Lab environment with NumPy, the
repository's FormalGen package and Lean 4.35.0.

```sh
python3 -B experiment.py --check
python3 -B swaps.py --check
python3 -B vote_trials.py --check
python3 -B boundary.py --check
python3 -B verify.py --check
python3 -B test_reference.py -v
```

[FormalGen](verify.py) checks 18 Lean theorems covering the local
symmetry argument, invariance of every finite word, separation given
a distance bound, disjoint voting, tie logic and the composition test.
The distance searches, learned model, full-panel construction and Python
execution are checked separately. [Eight tests](test_reference.py)
include exhaustive small permutation and word controls and all 39,203
subsets of up to eight complementary swaps on the normalized 64 tray.
Exactly 12,870 size-eight subsets require both answers for each tested
qualifying target. All smaller subsets resolve directly.

This is a calibration result for the specified finite, noiseless model.
It assumes complete cyclic command trays and stable wiring within a trial.
The swap bounds depend on this panel and the intervention depends on
an external ability to prepare the sum. Whether an instrument can
establish the reliability of that operation is still open.

carrier: catalytic_tape
geometry: anonymous command cycles with a moving reference
tape-native loop: borrow, disturb, extract, restore, calibrate, probe, replay
repro: python3 -B experiment.py --check
hardware dependency: none
