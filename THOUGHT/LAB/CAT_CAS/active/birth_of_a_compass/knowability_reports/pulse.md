# A single measurement can keep exposing errors as the model changes

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_pulse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, designing interventions by constructing an undetected response
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim

Research-Gate: diagnostic constructive identities and interference counterexamples

**The persistent Compass recovered all 12 signal devices, including the
two that defeated [Cuts](cuts.md).** On the 18-state device, it exposed
six more errors by comparing revised predictions with readings it had
already bought. Each led to a distinct ordinary experiment and a
verified expansion of the model. It withheld certification on the silent
control. The random control got 11/12. The single win over random is
consistent with chance.

I supplied a stronger actuator, a class of candidate probes, the rule for
constructing blind responses, the search and memory procedures, linear
model fitting and dimension targets. The learner chose the concrete
probes, extracted failing words, revised its model and checked its
records again without guidance between revisions. Only ordinary
counterexample words persisted between devices. The actuator and
revision rules remained fixed. The phase schedule below is my separate
deduction after scoring.

[Persistent goal](GROWTH_TEST.md) · [Frozen protocol](PULSE_TEST.md) 358001ac9 ·
[Learner](pulse.py) and [grader](audit_pulse.py) 81015dce3 ·
[Records](pulse_stream.jsonl) · [Independent algebra check](pulse_identity.py)

```sh
python3 -B audit_pulse.py check
python3 -B pulse_identity.py check
```

## What changed at the previous wall

With ordinary actions, a ten-site ring has one returning word among
4^10 possible first laps. A single ordinary experiment can exclude at
most one of those rings along the all-zero transcript. Both earlier
jobs used 25,000 readings each without success.

Now each slot may combine four actions on the same state with complex
weights before the next action. This requires access inside the software
plant. Combining recorded scalar readings afterward would still require
buying those readings. The sensor remains the final complex return.
By linearity, a length k mixed return is the weighted sum over all
ordinary length k words, with each word weighted by the product of its
slot coefficients. If exactly one word contributes, even all weights
equal to one suffice at the first complete lap.

On the first old ring the learner received 1 at length ten and isolated
3313033020 without a seed word. Full recovery took 351 readings, including
31 mixed, and 7,936 action applications. On the second it tried its
inherited word and finished in 320 readings without mixtures, compared
with 351 cold. New rings had 12, 16, 20 and 24 states. Equal weights
alone also solved all six rings.

The 24-state ring gave **23 linked rank additions from one failing
ordinary word**. Each counted link after the first requires that deleting
the parent's physical coordinate prevents all paths to the child's
coordinate, checked in the hidden system. The signal cost 1,862 reads
including 82 mixed, 94,818 action applications, 6,072 vector additions
and 8,096 weight products for the complete model. Equal weights cold
took 1,858 reads. The depth measures physical dependence. One
counterexample can contain all these cuts, so this gives no basis for
claiming 23 independent inventions.

## How a failed prediction generates a new experiment

For each previously probed length k, distribute old recipes cyclically
among k slots. At each slot j find a nonzero vector x_j annihilating
the assigned coefficient rows under the bilinear pairing. Skip the
design if an assigned set has full rank. The hypothetical response

    R(u) = product over slots j of (u_j · x_j)

vanishes on every old recipe of that length. Pick each new row uniformly
from full fourth-root phase rows starting with 1 that give a nonzero
factor. This separates the hypothetical response from zero. The actual
device might have a different missing response.

There is a sufficient test for whether this is a genuine competing
explanation within the requested dimension D. An extra chain of k+1
states, with letter a advancing step j by weight x_j[a], contributes
R only at length k when read at its end. Take the direct sum with the
current fitted n-state model, which has passed all old readings before
search. The combined initial state and output pair to 1 at time zero,
so a basis change makes them the first coordinate and its dual.
When n+k+1 ≤ D this gives two admissible linear models with identical
previous returns and different predictions now. **59 of 65** witnessed
live designs on signal devices and **70 of 93** on silence meet this
sufficient bound. The rest certify an untested tensor direction only.
The constructed alternatives need not belong to the planted ring family.

When a mixed error is nonzero, it is a linear combination of four
ordinary substitutions at any one slot. At least one must disagree.
Test up to three and infer the fourth if necessary. Repeat, then confirm
the resulting ordinary word. The [Cuts procedure](cuts.md) localizes
a failed transition, adds an independent preparation and test and
refits. At rank D an invertible measured block spans every compatible
realization of dimension at most D. Fitting its one-step images then
fixes the return of every finite word. All signal targets equaled the
actual sizes. This conditional proof assumes exact complex linearity.

## Where interference matters

Each opposed cell sends xy onward with sign +1 and yx with sign −1.
For successive coefficient rows u,v its gain is

    u[x] v[y] − u[y] v[x].

A full lap multiplies these determinants. Repeating one row cancels
every cell, even if the phase differs across letters. All six opposed
cases defeated both constant controls.

On the six-cell device the first successful length-12 mixture gave
−16−16i. The learner isolated 232303120102, then grew from rank 1
to 12. At ranks 12 through 17, stored mixtures each contradicted the
new fit. Four of these six contradictions used the original successful
mixture. Specializing them still required fresh readings. The six
resulting words were 232303120120, 232303121002, 232303210102,
232330120102, 233203120102 and 322303120102. Final rank was 18,
physical dependency depth two, total cost 1,175 reads including 140
mixed and 34,044 applications. Across the panel there were 16
such cases of reusing a stored mixture.

On repeating the four-cell device with closing gain i, four inherited
errors enabled recovery without mixing in 474 reads and 8,068
applications versus 565 reads cold. Neither repeat required memory
for eventual success.

## Cost and falsifiers

Totals for 12 signal cases. Exact includes externally verified correct
direct answers. Open means the solver withheld a certificate. Mixed
reads are included in reads. Unsuccessful arms often stopped earlier.

| Arm | Exact | Wrong | Open | Reads | Mixed | Applications | Vector adds | Weight products |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistent | 12 | 0 | 0 | 7,914 | 569 | 268,396 | 23,838 | 31,784 |
| Same design cold | 11 | 0 | 1 | 7,041 | 779 | 256,854 | 35,910 | 47,880 |
| Independent phases | 11 | 0 | 1 | 6,997 | 735 | 254,196 | 33,948 | 45,264 |
| Constant through time | 6 | 0 | 6 | 5,827 | 885 | 243,620 | 41,982 | 55,976 |
| Equal weights | 6 | 0 | 6 | 5,289 | 347 | 212,084 | 18,330 | 24,440 |
| Direct broad | 1 | 11 | 0 | 360 | 0 | 1,640 | 0 | 0 |

On the separate zero device, target ten and actual dimension one, the
persistent learner stopped at rank one after 128 reads including 97
mixed, 5,460 applications, 3,720 additions and 4,960 products. Its
prediction was correct but uncertified. Cold, random, constant and equal
weights also withheld after 106, 113, 104 and 14 reads. Direct answered
correctly in 21. The ledger includes all zero-control costs.

Each mixed slot costs four applications, three vector additions and
four weight products, doubled for reverse replay while popping the state
history and verifying restoration. Ordinary slots cost two applications
with replay. Measured real and imaginary components used at most five
magnitude bits in the live arm. No noise, hardware or speed claim.

Separately the grader checked 78 final answers or models including the
control. For the five instrument arms it checked 558 growth events
against the available measurement records and hidden preparation and
test spans, 88 isolations and 519 blind witnesses. These checks were
outside learner access. Recording all arms with verification took
22.85 s elapsed, 22.83 s CPU. Byte-identical replay took 22.21 s elapsed
and CPU. Both peaked at 420,704 KiB RSS. These are combined costs.
Per-arm CPU and memory were not isolated.

Cold and random both missed the six-cell device. At the second full
length-12 probe their conditional chances of detection and the live
arm's were **identical at (3/4)^6 = 729/4096**. The algebra check counts
the actual eligible row pairs per cell. The live history changed the
draws. Its hit alone cannot establish a benefit from guided selection.

## An invariant after scoring

Give each letter a different fourth root z_a = i^a. At time t choose
coefficient z_a^t. For k distinct letters and k consecutive slots
starting at s, the alternating sum over their permutations equals

    det[(z_a)^(s+j)] = (product of z_a^s) × (product over a before b of (z_b − z_a)).

Factor the starting powers out of the columns and use the Vandermonde
determinant. No factor vanishes. The checker verified all 256 ordered
cases across offsets and widths one through four. Thus the same periodic
drive excites a full lap of any serial chain of these alternating cells
even with unknown boundaries and mixed widths, provided the lap has
nonzero closing gain and no other returning path interferes. One must
still find the return length. Outside that contract, xy − i yx with
x=0 and y=1 already vanishes at offset zero.

The learner never received this schedule. The next question is whether
it can derive a reusable generator from the structure of experiments
that cancel, then predict where that generator will fail. A meaningful
test must withhold the schedule and cell boundaries and compare with
an equally funded independent phase search on new devices.
