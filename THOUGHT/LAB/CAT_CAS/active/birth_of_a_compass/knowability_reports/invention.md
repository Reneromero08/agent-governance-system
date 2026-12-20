# Can the observer build the branching instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_invention.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a two-query instrument from anonymous row utilities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite decision theory, external clock and atomic queries

Research-Gate: diagnostic exact finite synthesis and counterexamples only

**The compiler constructed the instrument without receiving the wiring.**
It compared 3 with 7, then on raw zero queried 2 with 5 and inverted
the reply. On raw one it queried 2 with 3 and kept the reply. These raw
polarities belong to the shuffled fixture. Its learned decoder earned
36 of 48, the one-bit upper bound from the [delayed reference](delayed_reference.md).
Only the verifier knows the prime names.

[Protocol](INSTRUMENT_TEST.md) and [compiler](instrument.py) were committed
at 31859a814 before the [independent checker](check_invention.py) was written.
Run the REPRO command above here. All counts below are exact integers.

## What was given

We supplied the compiler, two atomic binary queries with one mutable bit
between them, a fixed clock and a later decision. Each of eight anonymous
calibration handles has a table of target counts by late symbol. The counts
cover the entire 48-case population. The first stage sees no sensor menu.
The second receives the compiled utilities and one binary mask per available
sensor, aligned to those same handles. The deployed program receives no
handle, only probe replies and then the late symbol. It overwrites the
branch bit and the final decoder sees only that bit and the late symbol.

This is supervised synthesis on known payoffs across new interfaces.
No majority operation, axes, branch order, winning threshold or worked
policy appears in the compiler. The test does not establish generalization
to unseen labels or discovery of the calibration correspondence. This is
a new Compass component, not a self-edit by Reader 90.

## Invariant that removes the program search

For a proposed terminal decoder, let u(i,b) count the correct decisions
on row i if we store b. Charge u(i,0) once. The only remaining quantity
is d(i) = u(i,1) − u(i,0). For any cell C sharing a two-query transcript
the optimal extra credit is max(0, sum of d over C). Mixing positive and
negative rows in a cell wastes the smaller of their two absolute masses.

**A second query is useful to the extent that it prevents cancellation
inside the branch that will actually use it.** For a fixed first query,
maximize each branch separately. Requiring the same second query on both
branches gives the fixed ceiling. Permitting each row its own message
gives the full-information ceiling. If the two-query maximum falls short,
no legal router reaches that ceiling. Conversely an emitted program
attaining it is a witness. This argument permits ties and imbalanced payoffs.

Late symbols with proportional vectors of target-count differences can
share an optimal decoder up to a sign. On either message cell their summed
differences have the same sign after orientation. A zero vector contributes
no preference. Thus four decoder choices per distinct oriented direction
suffice. Swapping both message labels changes d to −d and leaves the
attainable score unchanged. Equal differences need only the largest base.
The compiler never loops over triples of sensor addresses. For p directions,
n rows and m probes it considers up to 4^p decoder assignments, uses
a 2^n subset-sum cache per retained difference vector and compares O(m²)
branch options per vector. This is expensive offline. The one-bit bound
does not count immutable tables, addressing, restoration or the external
clock. No runtime advantage is claimed.

## An exact rule for the original menu

Call a comparison with prime 2 a star. The other comparisons are crosses.
**The ceiling is attainable exactly when a cross is available together
with a star at one of its ends and a star at the remaining port.**

Every optimal encoder is majority of three independently oriented
relative bits, up to complement. A star as first query leaves AND or OR
of two free bits. Neither is an affine binary reading. For a cross between
a and b, on the branch where the oriented bits agree the answer must
copy one of them. On the opposite branch it must copy the remaining bit.
The other crosses give only a parity of two independent free bits there.
Thus both indicated stars are necessary and sufficient. With no star all
available replies are invariant to simultaneous inversion of the three
relations and the score is chance. Otherwise a single star already gets 32.

This rule was derived after synthesis and checked separately against all
63 physical menus. It was never supplied as a filter.

| Menu class | Menus | Adaptive | Fixed |
|---|---:|---:|---:|
| No star | 7 | 24 | 24 |
| Star but missing routing condition | 31 | 32 | 32 |
| Routing condition satisfied | 25 | 36 | 32 |

## Controls and transfer

The independent solver builds reachable retained partitions directly,
then optimizes each joint message and late-symbol cell by label counts.
It agreed on all three extrema, including after reversing handles and
reversing and complementing the columns. The checker replays every emitted
program and checks the time of the late call.

- Of 6,545 triples from all 35 distinct balanced binary cuts modulo
  polarity, 3,510 reach 36. In 788 of these, fixed pairs cannot. The
  triples include physical examples and are an exhaustive family, not
  independent statistical observations.
- On 32 asymmetric seven-handle tasks the ceiling was attained on 19.
  Routing strictly helped on seven, three of which still missed the ceiling.
- Complementing the three relations in the calibration pairing without
  recompiling reduced 36 to 12. More strongly, the observed sensor and
  late-symbol inputs have the same distribution under the two pairings,
  while the correct label flips. Any one frozen program earns 48 total
  across the two worlds. Without a shared reference or feedback, no policy
  can guarantee above 24 in both. That is the next missing capability.

The [independent board result](../../../../_refactor/handoffs/KBQA-20261220102359.md)
motivated checking for indistinguishable senders and a direct shortcut.
OpenCode Go DeepSeek Flash assisted with exploration and adversarial review.
The parent chose the proof, implemented both algorithms and verified the
results. No published novelty, hardware or open-ended autonomy claim.
