# Equal confidence, opposite questions

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B choices.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, measure the memory needed for the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 plans with a final probe menu

The Compass can be exactly halfway to either answer in two histories
and need opposite experiments next. Here is a four-port example.

| Earlier question | Current reply groups | Flip port 2 next | Reverse port order next |
| --- | --- | --- | --- |
| Quarter turn on ports 1 and 2 | 12 groups of 16 yes and 16 no | Every answer certain | Every answer 50/50 |
| Swap ports 3 and 4 | 12 groups of 16 yes and 16 no | Every answer 50/50 | Every answer certain |

All four entries in the last two columns apply to **every possible
reply**, with 384 hidden frames in each experiment. Even the sizes
of the reply groups do not distinguish the two histories. The flip
gives 24 groups of 16 in each history. The reversal gives 96 groups
of four in each. In the top row the more detailed observation leaves
the target completely unknown.

Try [the small example](opposites.py) with `python -B opposites.py check`.
Signed one-line notation for the first questions is (2,−1,3,4) and
(1,2,4,3). The common menu is (1,−2,3,4) and (4,3,2,1). This symmetric
example was chosen after the calculation. The original search also
saved a [different conflict](choice.holo).

## What is hidden and what is remembered?

A frame m is a uniform signed permutation of four ports. Our question
is whether its first two signs agree. Each probe a returns the full
conjugate m⁻¹am. A plan fixes its probes without looking at individual
replies. The final observer receives the complete record. Success
means that every reply class in the resulting partition settles the
question. When this fails, some classes may still be decisive.

The planner remembers earlier probes through a finite code. It sends
this code before seeing which probes will be available next. It cannot
see the realized replies. These are memory bounds on the **planner
of experiments**. They do not measure the observer's storage, the
number of EIGEN_BUDDY weights or the size of a shared lookup table.

[Neon's two-probe result](../../neon_compass_aids/knowability_bridge/complementary_and_2probe.py)
and the [adaptive audit](../testing_the_second_question/REPORT.md)
motivate this test. Uniform sampling of orbit representatives gives
73.681% unanimous pairs, uniform sampling of all ordered probes gives
79.476%. Both have the same six confidence profiles. The earlier
tetrahedron describes a distribution of current confidence. The new
test asks which actions distinguish the remaining possibilities.

## Memory for forecasting

Reader ten learned [when one signal determines a needed answer](DECODER.md).
We applied that rule to the public atlas, using a reply cell as the
signal and sign agreement as the needed answer. Its test agreed with
the direct vote count on all 175 partitions. The following partition
search, symmetry calculation and coding algorithms are supplied audits.
The model did not invent these mathematics or acquire a new weight slot.

We rebuilt the 67,200 transitions by intersecting each partition with
each literal probe, without group reduction. Two records may share
a forecast code only if they give the same output now and after every
finite fixed sequence of later probes. Start by grouping equal current
outputs, then split a group whenever some probe leads to different
groups. Each of the following partitions was stable after **one** such
refinement. A second pass checked stability for all successors.

| Output to predict | Classes now | Classes for every continuation | Fixed bits |
| --- | ---: | ---: | ---: |
| Is the answer guaranteed? | 2 | 96 | 7 |
| Confidence histogram | 6 | 112 | 7 |
| Conditional yes fraction indexed by every possible frame | 28 | 112 | 7 |
| Number of distinct replies | 9 | 175 | 8 |

For the third row we give the planner the entire function mapping
each possible frame to the vote fraction in its reply cell. This is a
comparison of hypothetical histories. The actual frame stays hidden.
The second row uses the prior atlas thresholds 2/3, 3/4 and 1.

[Futures.lean](Futures.lean) shows why stability suffices for all
finite words and why a separating word forces different codes.
[Python](future.py) checks the finite assumptions, finds a separator
for every pair of distinct codes and saves [the partitions and checks](futures.holo).
Among 1,698 unordered pairs of distinct one-probe partitions with
equal profiles, 1,664 allow some single next probe to distinguish
their guarantees. Of 376 with identical vote fractions at every frame
and equal cell sizes, 352 still differ on a next probe.

## What those 96 states remember

Consider two possible frames m and hm. They give the same reply to
a probe exactly when h commutes with it. An earlier record restricts
h to a subgroup H, the intersection of the earlier centralizers.
For a fixed plan we have to handle every m. A transformation h can
change the desired vote for some m unless it takes the first two
coordinates to that same unordered pair with matching signs. There
are 352 such potentially harmful transformations in the full group.

For each harmful h still in H, keep the set of probes that commute
with it. The guarantee fails for a proposed list exactly when **one
of those sets contains the entire list**. A set contained in another
set is redundant. Keep only the maximal sets. When a probe is
added, discard each set that does not contain it.

This gives 96 distinct families, with at most 27 maximal sets in
any family. Independently computing them on signed basis vectors
gave exactly the same classes as the learned veto followed by
partition refinement. All 67,200 updates agreed. [Lean](Survivors.lean)
checks the update and the dominance criterion for sets of possible
future failures. [The finite check](survivors.py) supplies the group
counts and the mapping to that theorem.

With the full B4 action set, the union of each family's sets already
distinguishes all 96 families. This one-step shortcut can fail when
the menu is restricted. After (1,−2,4,−3) or (1,3,−2,−4), make only
(1,2,4,3) and (4,2,3,1) available. Neither alone guarantees success
in either history. Together they settle only the second history.
The [direct verifier](survivors.holo) checks each of those claims.

## Memory for choosing one last probe

The [decision protocol](CHOICE_PLAN.md) was committed in ad5744c4f
before scoring. The planner sends its code, then receives a nonempty
menu and picks one probe. It must win whenever some member wins.
It need not predict whether it won or update the code again.

| Earlier history allowed | Different sets of winning probes | Minimum codes for optimal choice | Bits |
| --- | ---: | ---: | ---: |
| Exactly one earlier probe | 63 | 32 | 5 |
| Any fixed earlier list, including none | 96 | 51 | 6 |

Suppose one history wins with any probe in S and another with any
probe in T. If S is contained in T, a shared preference order can
serve both. Put S first, then the rest of T. This works for an entire
chain of nested winning sets. If neither contains the other, choose
a menu of two probes, one exclusive to S and one exclusive to T.
The histories require opposite choices. They cannot share a code.

The [certificate](choice.holo) gives both the ranking for each code
and a matching lower bound. In the general case 51 histories have
pairwise incompatible demands, witnessed by 1,275 different pairs of
histories. In the one-probe case 32 histories require 496 pairwise
separations. Every winning action precedes every losing action under
its code. [Choice.lean](Choice.lean) checks the conflict argument
and the implication from preference order to optimal choice.

## How often the difference matters

For each of 384 equally weighted first probes, take each unordered
pair of distinct final probes, allowing the first probe to reappear.
This gives exactly 28,237,824 cases. The rate counts plans guaranteed
to settle the question. Even a fully informed planner sometimes has
no winning choice.

| Planner information | Codes | Successful cases | Rate |
| --- | ---: | ---: | ---: |
| Random choice, expected | 1 | 22,442,268 | 79.476% |
| Best choice using the menu alone | 1 | 25,070,164 | 88.782% |
| Current certainty flag | 2 | 25,070,164 | 88.782% |
| Current confidence profile | 6 | 25,459,780 | 90.162% |
| Current vote fraction for every possible frame | 28 | 25,509,740 | 90.339% |
| Optimal control code | 32 | 26,236,268 | 92.912% |
| Full first probe | 384 | 26,236,268 | 92.912% |

For each summary and menu, the comparison chooses the option that
wins for the largest number of first probes with that summary.
The five-bit code ties full history and recovers 776,488 cases over
the best confidence-profile planner. This is an exact comparison
under the specified prior. It gives the learner a target with an
attainable ceiling. It is not a measured improvement to its autonomous
planning procedure.

A [separate checker](crosscheck.py) used 192 × 192 opposite-vote
collision matrices from raw conjugations. A pair of probes guarantees
success exactly when their two matrices have disjoint support.
It recovered the 96 winning sets, checked the two covers and compared
every pair of menu frequencies directly. [Direct receipt](direct.holo).
FormalGen locked the Lean statements and rejected mutated controls.
The finite enumerations remain Python checks.

Run `python -B future.py check`, `python -B survivors.py check`,
`python -B choices.py check`, `python -B crosscheck.py check` and
`python -B opposites.py check` in this directory with the Lab interpreter
and Lean 4.35. All data remain local to the Lab.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the certificate of simultaneous decisions, read, undo and verify SHA-256 restoration
repro: python -B choices.py check
hardware dependency: none
