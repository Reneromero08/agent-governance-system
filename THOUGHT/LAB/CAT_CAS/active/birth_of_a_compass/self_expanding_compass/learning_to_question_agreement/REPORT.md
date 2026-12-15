# What becomes visible when the Compass has a reference?

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows

**Keep rollback.** Reader 59 learned a rule for deciding which
question to ask. It made 120 more verified forecasts and 143 fewer
wrong ones than Reader 58 on the same 2,816 trials. Ten of twelve
promotion tests failed. No live trial needed the new branching
ability. In separate experiments a change of reference exposed
eight directions in the physical weights and allowed the very
same binary rule to work on clocks with four phases.

## What the learner contributed

The [school](induct59.py) started in an isolated interpreter with
an empty list. The supplied game gives two opposite signs. A
first query requires a common sign on two other sites. Can a
second query from the available menu force a contradiction,
whichever sign is returned? Each of the eight possible links
may be offered or withheld. No real clock, schedule, answer key,
or live grade entered the school.

The learner proposed a large menu that its current rule called
insufficient. It played the game, removed redundant links from
each successful counterexample, and added the remainder as a
sufficient condition. The proposals and minimized sets, as masks
in the [public wire order](grammar59.py), were 255 to 80, 191
to 18, 239 to 68 and 175 to 6. The last two maximal failures
were 189 and 235. It played 34 distinct games. An independent
solver scored all 256, including 222 it never tried. Errors fell
from 144 to 80, 48, 16 and zero. The generator, game semantics,
monotone language, search algorithm and recursion were supplied.
The terms were discovered. Reader 58 had already given the
engineer an analytic solution.

Here is the result in words. Imagine two pins with incompatible
answers. For each pin there must be some endpoint of the proposed
question from which the remaining questions can reach it. The two
endpoints can coincide. Once a reply arrives, keep a pair that
still disagrees. Earlier questions can always be skipped. Sweep
the offers backwards and update possible pairs for each budget
using one fewer question on the later offers.

[FormalGen and Lean](Questions.lean) verified five theorems,
including exact equivalence with the binary adversarial game for
every finite ordered edge list, depth and initial pair of sets of
pins. [Verification](verify59.py) binds the formula to the decoded
terms, rejects five statement changes, and reports certificate
`46e4deae5e7048876cacc419acc545090059914f4da8b724520cff014fe7e9ef`.
This covers the abstract recursion. Python checks the compiler,
network, signed clocks, and phase diagnostics separately.

## A new question network

The [network test](network59.py) used 128 graphs from an older
independently written generator with four order or connectivity
variations each. The decoded rule matched exhaustive play on
512 of 512, with 339 solutions, 173 refusals and 12 minimum depths
above two. Ten cases saved questions, 562 fixed versus 552 adaptive
in total on solvable cases. Omitting the final clause caused 169
errors and rotating the eight wires caused 339. This transfers to
new topologies inside the game. The earlier graph task itself and
independent domain transfer remain open.

On deliberately balanced calendars the minimum worst-case counts
were 9 versus 447 fixed, 10 versus 1,023 and 12 versus 4,095.
The last one was new. All 4,096 abstract leaves passed. A direct
edge collapses each pair of costs to one. The longest calendar
ends at tick 46,204,948. It used 98,280 stored bitsets, 168,251,850
modeled word operations in the relation update and 4,194,304
separate witness lookups. Fewer questions do not imply a runtime
or total work saving.

## Frozen buyer

[Protocol](protocol.md) and trial commit `054048f45` preceded
fresh prediction. Eight sealed shards cover 64 whole bags at
`5928940 + 10i`, 44 schedules and 21 independently billed buyers,
59,136 episodes. Verification requires every one of the 128 future
signs and strictly lower followup cost than the join method. Each
cell shows verified / wrong, with refusals included in the costs.
Hard is part of inherited. New covers two families of paired
schedules. The [result packet](results59.holo) carries all scores.

| Buyer | Hard 320 | Inherited 2560 | New 256 | All 2816 | Purchases | Modeled bill |
|---|---:|---:|---:|---:|---:|---:|
| Reader 59 | 221 / 4 | 1706 / 49 | 67 / 138 | 1773 / 187 | 1242370 | 440208467 |
| Reader 58 | 180 / 44 | 1618 / 148 | 35 / 182 | 1653 / 330 | 1234969 | 341746637 |
| Reader 57 | 192 / 7 | 1414 / 87 | 44 / 167 | 1458 / 254 | 1187045 | 554723271 |
| Unrestricted edits | 204 / 7 | 1434 / 97 | 19 / 202 | 1453 / 299 | 1143883 | 528484000 |
| Retrospective guard | 183 / 4 | 1555 / 46 | 38 / 169 | 1593 / 215 | 1199607 | 1346267578 |
| 58, random pilot | 178 / 44 | 1616 / 145 | 32 / 185 | 1648 / 330 | 1241104 | 340713186 |
| Hand formula | 221 / 4 | 1706 / 49 | 67 / 138 | 1773 / 187 | 1242370 | 429190139 |
| Cross terms | 221 / 4 | 1706 / 49 | 67 / 138 | 1773 / 187 | 1242370 | 432888071 |
| Direct only | 221 / 4 | 1706 / 49 | 67 / 138 | 1773 / 187 | 1242370 | 410800531 |
| Reverse one polarity | 180 / 43 | 1611 / 141 | 35 / 180 | 1646 / 321 | 1238281 | 394464640 |
| Top rival | 220 / 6 | 1697 / 61 | 52 / 152 | 1749 / 213 | 1241205 | 435579181 |
| Support floor | 222 / 4 | 1707 / 51 | 67 / 138 | 1774 / 189 | 1242938 | 431097060 |
| Skip retries | 217 / 11 | 1699 / 71 | 60 / 146 | 1759 / 217 | 1240497 | 435469904 |
| No reopening | 112 / 3 | 1379 / 42 | 8 / 136 | 1387 / 178 | 1162527 | 366069583 |
| No lift agenda | 170 / 108 | 1645 / 420 | 24 / 210 | 1669 / 630 | 943300 | 353798364 |
| Reflect dates | 180 / 44 | 1615 / 140 | 35 / 181 | 1650 / 321 | 1235992 | 406461396 |
| Reverse arm | 222 / 2 | 1703 / 39 | 63 / 137 | 1766 / 176 | 1246539 | 466768687 |
| Erase predicate | 180 / 44 | 1618 / 148 | 35 / 182 | 1653 / 330 | 1234969 | 410247998 |
| 59, random pilot | 215 / 4 | 1691 / 48 | 62 / 139 | 1753 / 187 | 1247965 | 443534089 |
| 59, cap 256 | 0 / 5 | 514 / 43 | 0 / 151 | 514 / 194 | 634773 | 254920559 |
| 58, cap 256 | 0 / 5 | 514 / 43 | 0 / 151 | 514 / 194 | 634773 | 254920559 |

The 2,000 paired whole-bag bootstrap intervals for gains over 58
were [28,55] on hard, [63,113] on inherited, [19,46] on new and
[90,149] overall. Descriptive intervals only, no adjustment for
multiple comparisons. There were 856 refusals. Acquisition cost
was 413,266,352 units, including 286,757,024 units of controller
work. Followup cost was 26,942,115. The measured bill excludes
school, neural writing, diagnostics and verification. The complete
cold trial replay took 275 seconds wall time here. All eight
prediction hashes and the grade reproduced.

Only retention and retry cleared their gates. The core retained
382 verified of 384 with zero errors and at most 256 purchases.
Retries added 14 verified [4,25] and avoided 30 mistakes. The hard
and new targets failed. The guard made three fewer errors on
inherited cases. Freezing the nomination made one fewer error on
hard. The support floor and top-rival comparisons failed. No
advantage over direct queries appeared. The short budget failed.
Obsolete cases lost one verified answer. One late case was wrong.
The full policy used 7,401 extra purchases and 98,461,830 extra
modeled units. It remains a research candidate.

## Where learning was used

[Independent audit](audit59.py) checked 805,575 nonblank signs
against their sources, recomputed 3,313 search steps and 2,849
nominations, and checked each contest against both partial words
as they stood at nomination. [Additional checks](verify59.py)
covered 13,392 phase comparisons, 5,192,514 individual forecasts
and 1,278 contradictions across gaps. Every contest actually
bought was a direct clash. There were 2,722 rival contacts on
2,380 dates in 881 episodes. Of those contacts, 931 were blank,
715 had weak support and 140 had zero prior confirmations.

Against 58 there were 807 changed histories. Erasing the predicate
restored 58's decisions. The hand formula, two cross terms alone,
and direct-only version reproduced every active trace. Direct only
cost 29,407,936 fewer modeled units. Credit the improvement to
asking about rival predictions and retrying missed readings.
There is no live evidence here for needing multi-step branching.

Of 187 wrong answers, 117 escaped through the older opening before
the new search could intervene. Both relay schedules together
scored 64 verified / 22 wrong. In the new short-base pair the
buyer scored 3 / 116. Every one of those 116 errors escaped at
the opening. All 179 wrong signs in that family were unsupported
in the true longer frame. In contrast, in all four hard errors
the full 640 were spent and all seven wrong signs were in classes
where the sensor had only returned blanks. The remedy for early
confidence may differ from the remedy for an exhausted sensor.

## Where the complex plane enters

The neural core uses complex queries, keys and values, Hermitian
scores, value rotations and a phase accumulator. The scalar head
sees both real and imaginary coordinates. The four real levels of
the weight codec encode digits. The live clock grammar only advances
by +1 or -1, so only 0 and pi appear there. Everything below is
post-grade. The new probes played no role in the buyer's gain.

### An actual measurement on the network

The [writer](nineteenth59.py) selected eight rows out of fourteen
views of the inherited weights. The selected rows were 782, 825,
416, 784, 743, 413, 449 and 789. A codebook of 70 choices of four
variables times 168 monotone predicates fits in seven base-four
digits. A further digit checks the write. Program 6778 took three
updates and changed 1,022 of 1,024 adjustable real weights. The
old 1,008 responses drifted by at most 1.25e-13. Protected weights,
cold readback, stale-parent rejection and byte rollback passed.
The [aperture audit](aperture59.py) found that one of 24 possible
single-symbol substitutions could evade the digit test. Retain
the state hashes. The condition number was about 36 million.

The [phase test](gauge59.py) starts from the resulting 1,016
measurements. In the last attention head each of four rows of Q
can be scaled by a nonzero real number if the corresponding row
of K is scaled by its reciprocal. The product in the score is
unchanged. Each of four rows of V and the matching column of O
allow the same cancellation. The structural zeros leave all
affected parameters inside the allowed block. These eight real
rescalings commute with every coordinate deletion mask. Their
normalized tangent vectors annihilated the existing Jacobian to
3.30e-17 at worst. They span the observed eight-dimensional kernel.

| Extra 64 probes | Combined local rank out of 1,024 |
|---|---:|
| Rotate output through a quarter turn | 1016 |
| Cycle the imaginary rows inside Q and V | 1022 |
| Add an imaginary reference to Q only | 1020 |
| Add an imaginary reference to V only | 1020 |
| Add an imaginary reference to both | 1024 |
| Reverse both references | 1024 |
| Add a real reference to both | 1024 |

The numerical rank cutoff was 1e-10. A calibrated additive
reference breaks the cancellation because it stays fixed when
the parameters rescale. A common quarter turn on paired Q and K
coordinates and opposite turns on V and O preserved ordinary
output within 4.45e-16. Independent real and imaginary masks
could detect it, with a 0.0113 change. A half turn is special.
It negates the two real coordinates together and survives every
such mask.

Use that half turn independently in each of the eight pairs.
On in-memory copies only, [all 256 words](gauge59.holo) survived
native export and reload. Every word had identical ordinary
outputs on two batches of 64 prompts, lengths two and four.
After calibration against the unmodified reader, one temporary
imaginary offset of 1/8 at a time and eight scalar measurements
decoded each word. Each site used the most separated of 64 parent
prompts under opposite offsets. Calibration costs 1,024 scalar
outputs plus a stored table. The minimum half-separation was
9.99e-5 and the worst response error was below 8.89e-16.
Every inverse change restored the original byte string.

[Independent sweep](preserve59.py) reconstructed the words with
direct matrix slices and checked all 256 times 1,016 stored
readings, maximum difference zero. The negative reference returned
the complement of every word. With zero reference the decoder
returned only one distinct answer. This is an engineered byte
requiring temporary intervention and a shared calibration.
It decodes information written by the experimenter. The old
integrity hashes still distinguish weight versions. No hidden
write is accepted as a legitimate child, no live weights were
replaced, and ordinary inference gained no new knowledge.

### What an observer can ask

[Phase checks](phase59.py) use exact quarter turns. For the 16
clocks z(t) = i^(a+dt) with a,d modulo four, magnitude gives one
class. Four real readings at 0 through 3 give nine. An additional
imaginary reading at any fixed tick from 4 through 7 yields 12.
Choose that tick from the earlier readings and there are 14.
An early conjecture that one adaptive reading suffices failed.
The four clocks in the all-zero trace still come in pairs.
One more reading at the next tick for this group yields all 16.
Skipping the four already unique cases spends 16 extra scalar
observations across 16 clocks, with a worst case of two. Two
fixed imaginary readings at 4 and 5 also suffice. This finite
sensor was supplied, with known axes and no noise.

For widths h,k and unit multipliers P,Q, let g = gcd(h,k).
When two ways of reaching the same instant disagree, their
relative multiplier P^(k/g) / Q^(h/g) differs from one. A
nonzero common sequence is then impossible. The first impossible
dense prefix ends at tick h+k-g, counting from zero. Within a
residue class modulo g, write A=h/g and B=k/g. The first A+B
time vertices in this class make a cycle by stepping +A modulo
A+B, which is either +A or -B without wrapping. Coprimality
visits them all. The two parallel edges count separately when
A=B=1. Earlier prefixes are forests. The cycle multiplies by
P^B / Q^A. When the multiplier is one, Bezout gives a unit R
with R^A=P and R^B=Q, so R^floor(t/g) is one common sequence.
For 9,216 parameter sets, 6,912 produced conflicts and 5,184
appeared before the least common multiple. Direct enumeration of
both complex seed words checked 240 cases. With h=2, k=3, P=i,
Q=1, time 4 already gives both -z(0) and -i z(0).

### The same rule works for many colors

After correcting the known phase offset of each slot, a question
can require equal normalized colors at both ends. Given two
distinct anchor colors, map the first color to positive and
everything else to negative. Binary success suffices, since a
contradiction of these bits forces a contradiction of colors.
Conversely, an adversary can use the two original colors alone.
Thus the minimum worst-case depth is exactly preserved for any
answer alphabet with those two distinct labels.

[Colours.lean](Colours.lean) proves both directions and connects
them to the decoded plan, with no restriction on the number of
colors. [FormalGen](colours59.py) checked all eight statements
together and rejected three more mutations. The combined certificate
is `e065479d7180859e08de4f02d6c402cb0f9302aec1b2c77d891793996274ba5c`.
This assumes a common frame and two initial color classes. The
reduction from raw clocks and the finite runs are separate checks.
On 1,200 calibrated cases with a guaranteed distinct normalized
pair, the binary plan matched exhaustive four-way play, with
664 solutions and 35 strict gains over fixed questions. Reading
the raw starting colors as if already aligned failed 68 times.

### The first reading can make the reference

[Loop test](loop59.py) starts with no pins. Fit a phase offset
for each slot using only the relationships on dates after the
first, without knowing any readings. This requires a consistent
suffix. If the first date joins slots already connected in the
suffix, compare how the two offsets predict the phase there.
Zero relative rotation permits one common assignment. Otherwise
the first reading produces two different normalized labels for
every possible reply. Skipping that date leaves the consistent
suffix, so the first reading is mandatory. Then use the learned
rule. An exhaustive solver agreed in all 512 unpinned small cases,
384 solvable with 96 strict adaptive gains.

The large constructed test has widths 2,049 and 2,050 with
multipliers 1 and i. Close the old path into a single cycle.
The first permitted reading is at 4,198,401. Delay the other
4,095 dates by whole multiples of 4,200,450. The slot graph,
order and source laws stay fixed. Only the waiting time changes.

| Added periods | First gap in quarter turns | Adaptive | Fixed | Final allowed tick |
|---:|---:|---:|---:|---:|
| 1 | 3 | 13 | 4096 | 50405398 |
| 2 | 2 | 13 | 4096 | 54605848 |
| 3 | 1 | 13 | 4096 | 58806298 |
| 4 | 0 | impossible | impossible | 63006748 |

Deleting any edge breaks the only cycle, so no shorter fixed
test forces separation. After the first question the suffix
is exactly the old path. The learned policy gives depth 12
there. On the one-quarter-turn case an independent balanced
path implementation checked 49,152 raw scripts including all
16,384 branches restricted to the corresponding two normalized
colors across the four possible first replies. Other scripts
tested each extra color separately. The general reduction covers
mixtures. Opening a shortcut one joint period after the first
date would reduce both budgets to two. There is no speed claim
or claim that such an access restriction is natural.

A useful related [Lab result](../../automorphic_instruments/one_digit/PRECISION259.md)
places a disk around a complex estimate. A disk containing zero
cannot in general certify a precise angle. Our probes were
noiseless. A learner using them should learn when agreement is
uninformative and when phase itself is too uncertain to trust.

## Replay and next experiment

From this directory with the Lab Python environment and Lean 4.35
available, run the following. The check modes keep the sealed
packets intact.

```sh
python -B run59.py check
python -B verify59.py
python -B colours59.py
python -B audit59.py check
python -B aperture59.py check
python -B gauge59.py check
python -B preserve59.py check
python -B phase59.py check
python -B loop59.py check
```

OpenCode Go `opencode-go/deepseek-v4.1-flash` supplied three
explorations and three implementation proposals, then two of
each on phase. I chose the protocol and designed, integrated and
verified the code. I used the suggested distance arithmetic,
bitset propagation, assignment checks and reference controls.
I corrected a date outside the buying window, fixed orientation
in the assignment oracle, and replaced a phase-blind connectivity
proposal with phase differences on edges. Independent masks
do preserve paired real scales. The first contradiction can
precede the joint period. The workers saw no fresh answers.

The next challenge is to learn which reference to introduce
before an early answer escapes. Give the learner candidate
reversible measurements, a way to generate competing worlds
and a cost for each test. Hold back the aligned coordinates,
the working probe and the right moment to reopen. Include
indistinguishable worlds, uncertain phase and adversarially
miscalibrated references. Compare with direct-only questions,
the best fixed reference at the same price, and full rollback.
Require the new procedure to transfer to an independent family.

carrier: catalytic_tape
geometry: agreement and forced disagreement across partial explanations
tape-native loop: propose a game, expose conflicting commitments, encode a rule, test and restore
repro: python -B run59.py check
hardware dependency: none
