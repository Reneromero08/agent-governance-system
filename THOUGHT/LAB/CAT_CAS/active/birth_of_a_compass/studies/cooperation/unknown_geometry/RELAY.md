# How much shared evidence does it take to price recovery?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B blocks.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training

Give each family a list of how often it saw each local letter during
reliable calibration. Erase which example gave which letter. In every
binary hierarchy through **seven levels and 25 families**, those lists
plus at most **one reliable yes/no reply about a shared example**
determine both the minimum number of installations and the optimal
worst-case number of replies on that inventory, allowing one deployment
fault. Some panels require that extra information. Some remain
geometrically ambiguous even after the reply.

The size limit matters. At the same height with 48 families, two
independent ambiguous blocks already defeat a single reply for
installation cost. We have not looked for the first such failure
between 26 and 47 families. [The construction](#why-a-fixed-budget-eventually-fails)
gives an unbounded separation as the panel grows.

The [deployment experiment](../blind_deployment/README.md) tests what
happens after the quote. It separates placing a minimum bank from
actually using that bank when the family addresses remain ambiguous.

## What is counted

A family has two private settings. Every other setting belongs to a
letter class containing an entire sibling branch of the tree.
[The query game](README.md) defines the allowed questions. We ask
how much extra correspondence information is needed to predict two
numbers before deployment. The observer profiles, the ability to
present a particular calibration setting to a second observer and
the computation required to solve a candidate game are supplied.
A calibration link has to work correctly. The adversarial inversion
applies during deployment.

A reply is a single bit from the selected recipient. The source can
present either private setting. Neither the choice between these two
tokens nor the token identifier can transmit a message. The controller
may select the source and recipient by frequency list. It has to
succeed for all distinct observers matching those descriptions.

## How the controller chooses the question

1. Reconstruct all possible shapes from the frequency lists alone.
   Each external class size, divided by two, is a sibling's family
   count. The two ones record the private settings.
2. Predict the possible recipient sizes for each pair of observer
   profiles in every candidate shape. Choose a subset of sizes for
   a yes. Minimize the number of pairs of shapes that could still
   agree on the bit, breaking ties lexicographically. Skip a question
   that eliminates no pair. No deployment costs enter this choice.
3. After the reply, solve the known game for **any** surviving shape.
   In this bounded family they all give the same two costs. Even when
   this works, a policy for one survivor may be unusable on another.
   Implementing that policy on unnamed observers is a separate task.

The [decoder](decoder.py) implements this as `quote(cards, ask, exact_depth)`.
The only communication with the live panel after seeing the lists is
the callback `ask(source, recipient, yes_sizes)`. The other callback
receives only a compatible abstract shape. It may query a previously
verified depth or solve the game afresh.

**Where ambiguity can enter.** At a fork with a larger child of size b
and smaller child of size a, the largest entry across the current
sibling counts is b. Only the a families on the smaller side see it.
A proper subtree of the larger side has strictly fewer than b families.
Remove b from those a lists and a from the rest, then recurse. At an
equal split every family sees the same half size. Removing that entry
leaves a multiset whose allocation to the two halves can be ambiguous.
The decoder tries all compatible halves and their exact multiset
remainders. Thus disagreements between two consistent shapes must
eventually involve an equal split. The independent census generated
shapes in the opposite direction by joining smaller trees.

## Controlled comparison

The [protocol](ONE_BIT.md) at `81d6bd11` disclosed the earlier
[height-six paired results](HOLDOUT_RESULTS.md). It froze the rule and
the new seventh level before seeing its outcomes. The installation
comparison and repeated blocks below are follow-ups. A second
[generator](relay_world.py) built shuffled matrices bottom-up to check
every admissible choice of observer and private setting. Every selected
question gave a definite bit for each candidate.

| Height limit | Possible shapes | Shapes sharing lists | Candidate pairs | Rule | Pairs still indistinguishable | Different reply costs left |
| ---: | ---: | ---: | ---: | --- | ---: | ---: |
| 6 | 111,460 | 844 | 435 | Largest class | 45 | 0 |
| 6 | 111,460 | 844 | 435 | Chosen subset | 20 | 0 |
| 7 | 1,066,819 | 6,845 | 3,511 | Chosen subset | 94 | 0 |

The domains overlap. Most lists identify one shape directly. The
height-seven survey had 3,396 groups with at least two shapes. The
controller asked a question in 3,359 groups. Of 6,755 possible
outcomes across the ambiguous groups, 86 still left two or more
candidates. In all 86, both costs agreed. The 94 unresolved pairs
involved 176 distinct shapes. We reused 37 earlier costs and verified
139 new optima. This is an exhaustive comparison of what the
observations determine. It does not require a million depth searches.

The [relay record](relay.json) covers 7,301,824 directed choices of
two observers and a private token at height seven including 61,856
eligible choices for the selected tests. The new synthetic
instruments allow nine letters. For each new optimum the Rust
search returned a policy that was recompiled on shuffled letters
and checked against every possible faulty copy plus no fault.
There were 538,378 assignments and 58,783 distinct paths. The
independent verifier checked 20,695 rejection records for the
four cases above the counting bound. The tape was restored on
all 7,828 loans across the two surveys and new policies.

**Why zero extra answers cannot suffice.** In an earlier matched pair,
48 settings and 80 copies require either nine or ten replies. The
local profiles agree exactly. A recipient with counts
`1 1 2 2 4 6 8 24` sees a private setting of a source with counts
`1 1 2 2 2 16 24` in a class of 8 or 24 respectively. The selected
question asks whether its class has size 24. On all 18 previously
known different-depth pairs, [new labels](test_relay.py) gave the
correct answer for both panels. Deliberately substituting a token on
the opposite side of the chosen predicate caused all 36 estimates
of depth to fail. This is a targeted corruption test.

## Why a fixed budget eventually fails

Across the 3,396 ambiguous groups, two also left installation cost
ambiguous before the relay. The group of four at size 24 had prices
(81, 9), (81, 9), (80, 9), (80, 9). The group at size 25 had prices
(84, 9), (84, 9), (83, 9), (83, 9). In both, the same rule selected
before seeing costs eliminated the installation ambiguity too.

Take one 80-copy and one 81-copy shape from the first group. Each
has 24 families and 48 settings. Their eight and nine terminal sibling
pairs give the difference by the [installation theorem](README.md).
The following are their **identical** complete public lists.

| Local counts | Families |
| --- | ---: |
| 1 1 2 2 2 4 12 24 | 8 |
| 1 1 2 2 6 12 24 | 4 |
| 1 1 2 4 4 12 24 | 4 |
| 1 1 2 8 12 24 | 4 |
| 1 1 4 6 12 24 | 2 |
| 1 1 10 12 24 | 2 |

Use the second row as source and the fifth as recipient. A source
token lies in a class of size 24 in the cheaper arrangement and
size 4 or 6 in the expensive one. This gives a one-bit test.

Now join m such blocks under a fixed binary tree. Allow the controller
to know which observers belong to which blocks. Every additional
external letter covers whole blocks, adding the same counts to
corresponding observers regardless of internal wiring. All original
classes have size below 48, so the local test can ignore the larger
classes. Joining blocks creates no new terminal sibling pairs.
If j blocks use the expensive wiring, the exact installation budget
for f errors is

$$
M = m\big(24(2f+1)+8\big)+j.
$$

For one fault this is **80m+j**. With two blocks, 160, 161 and 162
are all possible with identical frequency lists. More generally, a
question between blocks reports a size fixed by the top tree. A
question within one block can depend on only that block's wiring.
Even an oracle revealing a chosen block's full wiring bit must look
at all m blocks. Follow its decisions on the all-cheap input. If
any block is untouched, changing just that block leaves the entire
transcript unchanged and raises the correct answer by one. Reading
one bit per known block attains m. This bound concerns exact
**installation cost**. The argument gives no growing lower bound
for predicting deployment depth.

[Blocks.lean](Blocks.lean) constructs the two trees, computes equality
of their sorted lists by reduction, and stacks k+1 blocks in a chain.
It proves list equality for every wiring, the stock formula via
`Hierarchy.minimumStock`, and the lower and upper bounds for adaptive
deterministic decision trees with the wiring oracle. The reduction of
a two-observer question to at most one wiring bit and the concrete
choice of reader are argued above and checked separately in Python.
The finite survey is computational. The [FormalGen audit](blocks.json)
checks 18 new declarations and the 26 inherited ones.

[blocks.py](blocks.py) also tried all 62 binary configurations with
one through five blocks. The readout worked in all 4,128 eligible
cases. All 1,022,976 cross-block checks returned the size predicted
from the top tree alone. The 62 tape loans were restored. These are
synthetic observer experiments, with no extra pulse hardware assumed.

## Reproduce

Use the [Lab setup](README.md#replay) and run in this directory.

```sh
python3 -B relay.py --check
python3 -B blocks.py --check
python3 -B -m unittest -v test_panels test_holdout test_relay
```

carrier: catalytic_tape
geometry: partitions learned from paid letters and decision trees under one fault
tape-native loop: borrow, disturb, extract, restore, learn, plan, verify and replay
repro: python3 -B blocks.py --check
hardware dependency: none
