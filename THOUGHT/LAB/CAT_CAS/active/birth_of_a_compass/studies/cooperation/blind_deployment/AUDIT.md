# Checking the calibration and deployment bounds

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration

[Results and interface](README.md) - [Protocol](PROTOCOL.md) -
[Machine record](results.json) - [Proof record](proof.json)

## Why two different wirings can force an extra purchase

Give each private setting in each possible wiring one plus the
remaining number of tolerable errors, or zero if eliminated.
If both settings of one family in one wiring remain viable with
values u and v, a successful adaptive controller needs at least
u+v-1 unused copies of that family. Every other observer gives the
same answer for those two settings. At this family an adversary
can preserve their sum or reduce it by at most one while keeping
both viable whenever a value exceeds one. With two ones a final
distinguishing copy remains necessary.

Now compare family i in one wiring with family j in another. Suppose
every observer outside i and j sees the same letter for either
family in these respective wirings. Suppose also that each of i and
j has fewer remaining copies than the sum of its two values.
This is impossible in a winning policy.

* On an outside question give the common honest answer. At either
  i or j give the answer the other family would produce.
* Each family's sum stays strictly above its remaining copies.
  If the question separates its private settings, the sum drops
  by at most one and one copy is spent. If both still live and the
  question fails to distinguish them, their honest branch would
  immediately violate the individual lower bound. With one dead,
  the other can lose at most one unit.
* A final answer would have to name two different families. The
  argument survives adaptation and arbitrary numbers of outside
  questions.

For two remaining matchings on four names, every candidate pair
of families has this conflict. If the pair can be siblings, use
that wiring twice. Otherwise pick the two different wirings so that
each family has the same third family as its partner. The fourth
family sees both as belonging to the other pair. Thus at most
one family can have only 2f+1 copies. The other three each need
at least one more. With one known matching only two extra copies
are necessary.

[Action.lean](Action.lean) states the adaptive game as `Can`. Its
leaf condition requires agreement on both components of the target
even across different worlds. Theorems `demand`, `preserve` and
`conflict` apply to arbitrary sensors with private pairs. `quartet`
and `partners` verify the combinatorial cases. `ordinary` and
`unresolved` price one group. `Train` permits any binary predicate
of any one group's matching. This includes every allowed relay and
even grants tests that reveal the pairing through any local bit.

Against any adaptive calibration tree the adversary can keep each
group nonempty and leave two choices in every group questioned
fewer than twice. A first question has three possibilities and
only two answers. Questions about one group leave the other
groups independent. With h questions spent on a group its bill B
therefore satisfies both inequalities

$$
B \ge 8f+6, \qquad 2B+h \ge 2(8f+7).
$$

`cumulative` follows the adversary down the calibration tree,
summing over distinct groups. `tradeoff` obtains the rounded lower
bound for arbitrary f, k and group count. FormalGen checked 18
declarations with Lean 4.35.0. Dependencies are confined to
`propext`, `Classical.choice` and `Quot.sound`. The upper bound,
the sensor implementation and the finite searches are separate.

## A matching fixed code

Resolve up to floor(k/2) groups, stopping when all groups are
known. Ask about two potential partners of the first family, using
the second question only if necessary. Within each group designate
one-bit and two-bit families as follows. All bits are zero on other
groups, whose classes contain at least eight settings.

* For a resolved pair use one two-bit family. Its private settings
  give 01 and 10, its partner gives 11, and the other pair gives 00.
  The one-bit family marks just its second private setting.
  Each resolved group thus costs six bits before error correction.
* For an unresolved group use three two-bit families, each giving
  01 and 10 on its private pair. The first gives 11 for any other
  family in the group. The other two give 00 outside themselves.
  The fourth family marks just its second private setting. These
  seven bits work simultaneously for all three internal matchings.

Every setting has a distinct nonzero word in its group. Add f
layers of private indicator bits, one indicator per setting in each
layer. This adds 8f copies per group and increases every pairwise
distance by 2f. The code corrects f errors. It attains the lower
bound on the installation bill for every budget without requiring a
short adaptive deployment.

[stacks.py](stacks.py) tested every arrangement on one through four
groups, every k from zero through twice the group count, and f from
zero through three. It required the same code for every arrangement
surviving the same answers. The audit covers 120 wirings, 3,888
code instances, 944 distance checks and 1,607,232 assignments of
one or no error across settings, budgets and wirings.

## Anonymous panels without group labels

[groups.py](groups.py) generates balanced hierarchies by permuting
leaf addresses. [execution.py](execution.py) independently splits
the roster into equal halves recursively. Both give exactly three
wirings for four families and 315 for eight. The latter have 35
different top splits and 105 perfect matchings. For eight families
a receiving observer sees another's token in a class of size 2, 4
or 8. Every nonconstant binary test on those three outcomes is
an equality or its complement. Thus 28 unordered pairs times three
tests suffice for exhaustive calibration search. For four families
one test per pair suffices.

[calibrate.py](calibrate.py) chooses a question and requires both
children to succeed. [limits.py](limits.py) checks the negative
records by enumerating every legal split and requiring at least
one child already excluded at smaller depth or by an independent
count. A constant question can always be skipped. The search groups
states under renaming. The checker verifies every proposed permutation
and recovers the exact belief set from its pairwise supports. This is
valid here because each calibration transcript is a conjunction of
individual restrictions on pairwise sizes.

* A minimum purchase leaves one member of each sibling pair with
  three copies and the other with four. A common purchase must
  therefore split every possible sibling pair. For placement alone
  we enumerate all 70 choices of four families and their covered
  wirings. There is no five-answer solution.
* For autonomous deployment at this stock, two distinct remaining
  wirings with the same top split already obstruct success. Some
  group of four has different matchings and the conflict argument
  applies inside it. If a top split still has more than 2^d
  possibilities, d further answers cannot suffice. Even granting
  success to every terminal state with distinct top splits rules
  out seven answers. This relaxation need not give a working policy.
* Learning every pairing takes nine questions. Count distinct
  matchings at each branch and verify the remaining exclusions.
  Learning the entire tree needs at least nine by counting 315
  possibilities. One nine-question strategy accomplishes both.

| Excluded calibration budget | Purpose | Loss records | Nonconstant splits checked |
| ---: | --- | ---: | ---: |
| 5 | Common placement | 480 | 37,192 |
| 7 | Autonomous recovery | 318 | 24,013 |
| 8 | Learn the matching | 4 | 331 |
| 8 | Finish deployment in eight replies | 36 | 2,196 |
| 8 with variable stopping | At most sixteen combined | 3,390 | 245,423 |

## Deployment certificates and the combined bound

[deploy.rs](deploy.rs) constructs adaptive policies jointly across
surviving wirings. [execution.py](execution.py) decodes each program
without selecting an actual wiring. It checks stock along every prefix
and requires a unique target at each leaf. It then replays the
policy separately on renamed local letters for every setting, with
no error and with an inversion at every installed copy. If the copy
is unused the clean path remains unchanged. The recorded outcomes
are tuples of calibration length, installed count, worst deployment
length and number of wirings. The two retrospective guessing controls
keep both calibration history and stock fixed. They use one wiring to
plan and are checked on every survivor, including their chosen wiring.

The independent Python rejection game uses a separate row order and
an explicit set of possible labels. With d answers left, each target
still clean in at least one wiring needs d+1 binary transcripts.
Any other possible target needs at least one. Distinct targets require
disjoint transcripts. Short branches can be padded, with each flip in
the padding assigned to the same recovered target. A target possible
in several wirings is counted once. We enumerate legal predicates
at each family up to complementation and prune only by this count,
individual inventory, the exterior conflict, or duplicate live splits
at the same family. A constant on surviving rows is dispensable.

For the eight-reply deadline [speed.py](speed.py) uses the fact that
a policy on a set of wirings works on every subset.

1. Relabel one wiring as a reference. All 40,320 permutations cover
   the 315 possible choices. Exactly 128 preserve the reference.
   They reduce the other wirings to 15 classes. For 13 classes we
   exclude every one of 70 purchases. Allow the other two classes
   as a relaxation. This leaves 12,600 unordered pairs.
2. A triple containing an excluded pair cannot work. The 752
   remaining triples containing the reference reduce to 15 classes
   under the same permutations. We exclude all 70 purchases in
   every class. No terminal state with three or more wirings can
   meet the deadline. Pair and triple checks cover 15,096,043
   deployment splits. Excluding every purchase at seven replies
   for the reference also confirms the informed eight-reply floor.
3. Even if every surviving pair could be handled in eight deployment
   replies, no calibration tree of depth eight leaves only singletons
   and such pairs. The eight plus eight schedule is impossible.
4. For the exploratory total-budget check, allow early stopping
   whenever all surviving top splits are different. Grant these early
   stops unlimited deployment time. The eighth calibration answer is
   the last possible one because even an informed bank needs eight
   deployment replies. At that last answer enforce the relaxed pair
   bound above. Even this easier game has no sixteen-answer solution.

The [damage tests](test_decisions.py) include a direct zero-error
search without hierarchy pruning, a swapped link, fresh anonymous
names, malformed programs and false rejection records. All 1,277
tape loans in the main run were restored, with a separate registration
record. The search programs and exclusion records are regenerated
during replay. See the [reproduction commands](README.md#evidence-and-limits).

carrier: catalytic_tape
geometry: unknown sibling assignments and binary replies under bounded errors
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
