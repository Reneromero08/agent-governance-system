# A question that transfers between bands

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh colors212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**Four states force a third reply.** On the seven tested sites
and all eighteen prefix lengths, three answers are necessary
and sufficient for a single question that works across the 99
usable numerical states. This is a retrospective result. Each
of the three bands separately admits a binary question.

The reader is testing a rival explanation of an observed gas
ratio. The rival uses a finite Euler product with an unknown
number of factors. Its weights may vary over the registered
expanded box. The sender knows the length and sends a message
depending **only** on length. The reader knows the packet and
message and pays for one ratio. Its choice must exclude every
rival consistent with that message. Sending a different question
per packet or per band changes the communication model.

## Four states prove the negative result

Each row lists lengths that cannot all share one reply on a
specific state. Each number is a **factor count**, not a prime.
The states are local to the indicated band. In every row,
each of seven sites admits at least one of the listed lengths.
The [35 direct witnesses](t212_colors.json) include one choice
of weights per site fitting both numerical targets at once.

| Band | State | Cannot share | Largest witness error / tolerance |
|---|---:|---|---:|
| 212–214 | 26 | 25 and 19 | 0.998631 |
| 212–214 | 21 | 25 and 27 | 0.946061 |
| 208–210 | 11 | 21 and 27 | 0.996091 |
| 208–210 | 11 | 21 and 28 | 0.855012 |
| 212–214 | 31 | 19, 27 and 28 | 0.874056 |

If there are two replies, 19 and 27 must both receive the opposite
of 25. Likewise 27 and 28 must both receive the opposite of 21.
Thus 19, 27 and 28 all receive the same reply. The last row
forbids it. Removing any one of these four states lets a binary
code work on the remaining three. The record contains examples.
This establishes minimality under deletion for this witness.

The [general proof](ThreeReplies.lean) works for arbitrary
alphabets and observations. If 19 and 27 differ, their common
neighbour 25 forces a third reply. Otherwise the triple forces
27 and 28 to differ, and 21 forces a third reply. No search over
particular encoders is needed for this lower bound.

## The positive result

Use the same three replies on every state.

| Reply | Number of factors | Last prime |
|---|---|---|
| A | 11–24 | 31 through 89 |
| B | 25 | 97 |
| C | 26–28 | 101 through 107 |

The [policy](t212_colors.json) gives the site for each state and
reply. On every length and state its lower bound is at least
1.08966 times the tolerance, even allowing the target padding.
We used raw witnesses to prove failure and the larger padded
target rectangles to prove success. This brackets both target
conventions. A fixed-width binary encoding of three messages
costs two bits. These three messages convey less information than
a complete label for any of the eighteen lengths.

The lower and upper witnesses also leave a small interval of
tolerances where the conclusion holds. Holding weight boxes and
target definitions fixed, the admissible error must be strictly
less than the chosen tolerance. Both proofs hold throughout

$$
0.998631\cdot 10^{-5} \ \le \epsilon \le\ 1.08966\cdot10^{-5}.
$$

These endpoints round inward. Outside that interval these
witnesses alone do not settle the minimum. In particular the
negative margin at the registered tolerance is small.

## Why the first prediction seemed right

The [original transfer](TRANSFER212.md) allowed lengths 11, 25,
27 and 28. At packet 16, state 21, only $t=5,100$ exclude length
25. The other five sites exclude length 27. No common site exists.
The question about including 107 puts both in one group. This
failure was [predicted](t212_choices.json) before the answers.
All 35 minimal obstruction forecasts were correct on that menu.

On the [three-band comparison](t212_pool.json) with those four
lengths there are exactly two successful binary questions, up to
relabelling. Ask whether the length is exactly 25, or whether it
exceeds 25. On that sparse menu the latter asks whether prime
101 is present, equivalently 103. Prime 101 and prime 103 can
be told apart once length 26 is allowed.

The [expanded forecast](t212_lengths.json) held all 18 lengths
and the predicted site for every possible interval. The best
single cut asked whether the length exceeded 25. It predicted
35/35. The [measured outcome](t212_span.json) was 34/35 under
both target rules. At packet 23, state 26, lengths 19 and 25
cannot share a site. It was a missed conflict. This state and
packet 16 together defeat every single cutoff. An unrestricted
bit still works on this band alone. For example, ask whether the
length is 25 or 28.

## Ordered and arbitrary questions

For ordered length messages, every interval with no common
observation must have a boundary somewhere between its endpoints.
A singleton failure is impossible to repair with length alone.
Otherwise, among all failed intervals, take the earliest right
endpoint and place a boundary just before it. Discard every
interval it separates and repeat. Each selected interval uses
a fresh set of gaps, so every successful code needs at least
this many boundaries. The construction attains the bound.

[Lean](PrimeCuts.lean) proves this for any finite ordered set
of levels indexed from zero, with arbitrary states and sites.
The argument is the interval hitting and disjoint packing
principle applied to messages. On the 212–214 panel the
[ordered calculation](t212_order.json) gives twelve shortest
two-cut plans. For the three bands together, the first cutoff
can be anywhere from 19 to 24 and the second must be 25.
These are the six shortest ordered plans.

The [complete census](t212_colors.json) checks $2^{17}-1$
binary splits up to answer reversal. The counts below assume
site choices with hindsight.

| Included bands by lower endpoint | Padded | Both direct meshes |
|---|---:|---:|
| 208 | 512 | 512 |
| 210 | 16,384 | 24,576 |
| 212 | 8,192 | 16,384 |
| 208 and 210 | 128 | 128 |
| 208 and 212 | 0 | 0 |
| 210 and 212 | 0 | 4,096 |
| All three | 0 | 0 |

State 17 of 210–212 retains its [comparison fault](BAND210.md).
There are 33 + 31 + 35 usable states among 100 admissions.
The three-message result includes **99**, never 100. Earlier
retries are included. The [per-state digests](t212_bridges.json)
bind the 18 × 7 full comparisons per usable state, including
interior witnesses for passing products. No cell was unresolved.
A successful code here means the sites exist for each state. Its
construction used the reference tables. The six pooled plans
also pass 35/35 on the newest band using its [previously frozen
site choices](t212_code_replay.json). Selection of the partitions
came later. An unseen band is still needed to test transfer.

## What buying a second site changes

A joint fit requires the **same** weights at the two sites.
Among the original four lengths, 274 padded and 263 direct
site-pair and length cases survived both individual tests.
All but one padded and two direct cases had an immediate
common witness. For each remaining case, [the joint test](paired212.py)
projects each complex residual onto a fixed direction, divides
by an upper bound on its permitted projection and combines the
two real inequalities with nonnegative weights summing to one.
The coefficients of each shared prime variation are combined
before minimizing over the box. Separate target variations are
bounded separately. A lower bound of one contradicts a joint
strict fit, by Cauchy–Schwarz and the interval derivative bounds.

All three remaining cases [fail the joint test](t212_paired.json).
Packet 14 cannot match the 28-factor product simultaneously at
$t=1,100$ under either convention. Packet 23 cannot match the
25-factor product at $t=20,50$ on both direct meshes. The best
fixed pair still reaches 34/35. This additional analysis preserves
the original single-site grades.

## Proof scope

[Replay](REPLAY212.md) uses the local FormalGen source verifier
with Lean 4.35.0. Besides the logical proofs, the kernel checks
8,820 integer comparisons for the latest band, 1,782 positive
and 35 negative comparisons for the pooled code, and 420 bounds
for the later replay of the six choices. Python evaluates
interval arithmetic and binds numbers to witnesses and states.
The comparisons assume the numerical references and the exact
input boxes defined by the [protocol](TRANSFER212.md). These
finite results do not prove a general limit on what can be
inferred about a black hole.

carrier: catalytic_tape
geometry: a common message about length before choosing one Mellin ratio
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh colors212.py --check
hardware dependency: none
