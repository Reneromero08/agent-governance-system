# Kiln | Three familiar results opened three new experiments

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim

Research-Gate: compass-counterfactual/013

[Persistent objective](GROWTH_TEST.md) · [Protocol](KILN_TEST.md) and
[plan](../../../../_research/gates/compass-counterfactual/013.plan.json) ac23d0577
· [Controller](kiln.py) and [grader](audit_kiln.py) 8a8d869df ·
[Result](../../../../_research/gates/compass-counterfactual/013.result.json)
· [Prices](kiln_pairs.json) · [Stream](kiln_stream.jsonl) · [Final packet](kiln.holo)

**The Compass used a reading to make an unmeasured ingredient for its
next experiment three times in succession.** Each reading returned an
object it already had. Learning how the operation worked expanded what
it could reliably build. On 24 fresh devices, the controller delivered
every requested handbook and batch. Its total bill was 2,944 against
3,156 for the strongest registered alternative, a 6.7% saving. All three
groups met the gate. This is a finite result eligible for review.

## One chain, step by step

On six-bit device 995304 the stocks were 54, 19 and 21. The numbers are
binary product descriptions printed as integers. Order matters. The
table uses one-based reading numbers. Each measured answer was already
in the inventory before the experiment. The controller made the next
ingredient without observing its value and used it immediately.

| Reading | Tried | Got again | Inferred and made silently | Next question | Extra cost when generalization was withheld |
|---|---|---:|---|---|---:|
| 11 | 51 with 36 | 52 | 21 with 36 makes 39 | 39 with 39 | 27 |
| 12 | 39 with 39 | 54 | 39 with 53 makes 48 | 48 with 48 | 27 |
| 13 | 48 with 48 | 21 | 54 with 51 makes 20 | 36 with 20 | 17 |

Each restriction was applied separately. Keep the paid result and its
exact recipe, disable inference from that observation to other recipes,
then replan the entire remainder. The restricted controllers next tried
(36,21), (36,51) and (19,48) respectively. Even unlimited assembly using
their agreed recipes at that moment could not deliver the corresponding
ingredient. Each eventually supplied the same correct service for more
than the live price of 180. These price differences do not add. The
cold planner also spent 180 on this device. This example demonstrates
within-device inference. The transfer result comes from the full stream.

Across the stream, 18 consecutive question pairs involved a newly made
silent ingredient. Sixteen on 11 devices passed all three checks. On
995201 another agreed route was available. On 995301 replanning tied
the original bill. The 18 checks used 243 readings and 931 operations
including replayed prefixes, costing 2,875 separately. The intervention
tests this learner's use of a general rule. A reasoner allowed to use
the exact fact logically could recover its implications.

## What the Compass knew

[Graft](graft.md) allowed unrelated outputs for every recipe. Even a
perfect success predictor could not say where an untested success went.
Here a fixed promise connects outcomes. Each output bit depends on at
most two of the input positions. The learner received that bound, the
width, three stocks, and the ability to combine ordered pairs and read
the result. It did not receive the graph, change times, answer tables
or the generator's restriction to one position from each ingredient.

I supplied the hypothesis language, weighting, closure algorithm, cost,
controls and experiment selector. The learner tracked every distinct
allowed Boolean function separately per field. A measured result removed
disagreeing functions. When all remaining functions agreed, the controller
added the predicted product to a virtual inventory and recorded a recipe.
It repeated this process until its inventory stopped growing. It then
selected a pair with high disagreement and physically produced only the
missing ancestors that question required. Each operation emitted a new
handle. The controller had no access to the hidden value of a silent
handle. The grader compared the complete physical trace afterward.

The controller chose which hypotheses survived, the order of questions,
the construction plans and when to stop. Its .holo history carried the
sets of relevant input positions still possible at the previous width.
It reused them as weights on the same width, discarding old output
values. It never removed a hypothesis on the basis of past experience
alone. The generator reused portions of the wiring, changed right inputs
periodically, and redrew truth tables. The learner did not invent that
family, the two-position limit, or a new learning algorithm. Sol reviewed
the evidence criteria and the search argument when the Go dispatcher
could not allocate attributed scratch. The main agent implemented the run.

## Prices and independent replay

Each group contains eight boards. One unit buys an operation. Observing
its output costs eight more. Each controller also had to make a fresh
batch containing every reachable product from scratch, with reuse.
Building each nonstock product once attains the lower bound on batch
operations. CPU and memory are separate from this tariff.

| Width | Live | Cold | Local | First uncertain | Live measurements |
|---|---:|---:|---:|---:|---:|
| 4 | 730 | 785 | 799 | 1,268 | 70 |
| 5 | 938 | 1,002 | 1,137 | 1,697 | 78 |
| 6 | 1,276 | 1,369 | 1,682 | 2,589 | 94 |
| Total | 2,944 | 3,156 | 3,618 | 5,554 | 242 |
| Measurements | 242 | 265 | 257 | 534 | |
| Operations | 1,008 | 1,036 | 1,562 | 1,282 | |
| Pair inspections | 82,977 | 92,134 | 658,839 | 217,115 | |
| Max serialized answer and memory, bytes | 13,133 | 13,189 | 13,756 | 13,418 | |

Cold uses the same planner without inherited weights. Live was cheaper
on 15 devices, tied on seven and cost one unit more on each of two.
Local has its own persistent weights and chooses among ingredients
already in hand. First uses virtual closure and the earliest unresolved
pair. Complementing all bits gave identical decoded actions, deliveries
and charges. No device reached either cap. Live spent 242 operations
taking measurements, 21 preparing silently and 745 on fresh batches.
Every one of 36,169 reachable pair entries passed. Each combination
restored a two-byte loan checked by SHA-256.

The local arm spends heavily on preparation. As a post-score accounting
check, give it **free silent calibration** while charging live in full.
The same local decisions then cost 746, 968 and 1,344, leaving savings of
16, 30 and 68. This compares the same traces under a new price. A policy
optimized from scratch for that price might act differently.

Packet bytes summed to 112,929 with cumulative history, peaking at 7,867.
Serialized sizes omit transient planning and Python overhead. Recording
CPU seconds were about 0.50 live, 0.12 cold, 0.48 local, 0.28 first,
0.12 complement and 0.12 for interventions. Live pays first construction
of each shared library and packet handling. No runtime advantage is
claimed. Only these 24 deterministic devices were scored.

[Independent checker](kiln_check.py) regenerates the fixtures, enumerates
all 16 assignments to every pair of input bits, deduplicates full truth
vectors and detects essential positions by flipping them. It reproduces
the choices, silent builds, held inventories and bills of all four policies
and all restrictions. Delivery plus closure proves set equality. An
observed build proves membership and a closed inventory containing stock
covers every finite recipe. It is possible to know the entire reachable
handbook while one field still has 48 candidate functions, as on 995304.

## How much was necessary?

[Post-score analysis](kiln_limits.py) on the longest chain exhausts the
independent field models consistent with each prefix. The ingredients
in the third column below are impossible to make in some worlds before
the reading, even given its actual product as additional stock. After
the reading the stated recipe works in every surviving world.

| Reading | Worlds before | Ingredient | Worlds unable to build it | Worlds after |
|---|---:|---:|---:|---:|
| 11 | 6,432 | 39 | 1,668 | 1,560 |
| 12 | 1,560 | 48 | 90 | 189 |
| 13 | 189 | 20 | 65 | 57 |

Overriding the measured cell alone in each conflicting world gives the
same impossibility counts. This last control need not satisfy the
two-position promise. The counts are possibilities, not probabilities.

After the first ten readings the Compass spent seven more. Is seven
unavoidable? Consider the actual remaining trajectory. Retain a rival
for each surviving single-field function disagreeing with reality on
some reachable pair. Changing that field alone is legal and breaks
the handbook. Conversely, agreement everywhere reachable precludes a
first divergence. There were 28 such rivals. A measurement removes the
rivals it distinguishes. A silent step requires none of the remaining
rivals to oppose it. At each depth discard supersets of another residual
set. More evidence lets a controller simulate any later choice, skipping
a paid test if it has become certain.

The exact minimum was **seven further sensor calls** with the actual
stock and access constraints, ignoring the price of silent operations.
The successive numbers of undominated residuals were 1, 12, 43, 69, 54,
18, 13 and 1. If every actual reachable input is directly accessible
as a test without using that availability as extra evidence, three calls
cover the rivals. If instead the learner knows that each output depends
essentially on one position from each side, four calls suffice under
ordinary access. These are hindsight minima from this prefix. They do
not optimize total price or a policy over every possible reply.

Another seven-reading schedule avoids measuring all three highlighted
pairs. Its first question is (36,51). The particular route is replaceable.
The access penalty is real under the stated rules. [Lean](Kiln.lean)
verified monotonicity, both inclusions for agreement on reachable pairs
and correctness of silently produced ingredients in every surviving
model. [FormalGen](kiln_proof.py) rejected a mutated statement. The
finite searches and policy implementation were checked in Python.

## The remaining wall

A change to pair (1,1) on 995304 from 49 to 48 leaves every executed
calibration and batch operation unchanged. The handbook becomes false.
This changed law lies outside the supplied class. The experiment assumes
the very bound that lets the learner trust silent construction. A useful
next test would require the Compass to discover when its own rule language
has become inadequate and acquire a more expressive one while retaining
a defensible limit on undetected changes.

## Replay

```sh
python3 -B -W error audit_kiln.py check
python3 -B -W error kiln_check.py
python3 -B -W error kiln_limits.py
python3 -B -W error kiln_proof.py
```
