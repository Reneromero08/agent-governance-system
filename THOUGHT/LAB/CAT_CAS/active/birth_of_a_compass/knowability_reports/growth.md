# How many walls can one learner cross?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive construction and reuse of observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic reversible finite tables, no speed claim

Research-Gate: diagnostic finite theorem, failed closure and negative transfer

**One fresh start crossed two successive observable boundaries and produced
a correct model.** The continuous learner solved the same world by using
a probe from an earlier failure. Removing the memory did not remove the
skill. Blocking the probe's behavior did. There is no evidence yet that
a *previous world* was necessary for the next success.

[Persistent objective and frozen protocol](GROWTH_TEST.md) 1ab6d80c9 ·
[Sealed learner](growth.py) a232a4bfb · [All tables and traces](growth_results.json)
· [Grader](audit_growth.py) · [Independent replay](replay_growth.py) ·
[Post-run invariant](growth_invariant.py)

```sh
python3 -B audit_growth.py check
python3 -B replay_growth.py
python3 -B growth_invariant.py
```

## One experiment, no signals between discoveries

The Compass gets two stock samples a and b. Combining X with Y permutes
X according to Y. The right sample stays intact. Its sole reading is
whether the result lights a lamp. To assemble a new instrument the learner
can plug a sample into either side of a combination inside a previous
probe. It can make the other ingredient by running its own earlier recipes.
The simulator reverses every combination after the terminal reading and
checks the starting registers. No material names beyond a and b, size,
intermediate states, levels, grader corrections or next tasks are supplied.

The goal is prediction on arbitrary finite recipes. After each new test
the learner groups preparations with identical readings, keeps one per
group and predicts how combining them should behave. It challenges
substitution of a preparation for its representative inside the prediction.
A failed substitution becomes a new test. We supplied that search rule,
the language, the caps, reset access and the stopping rule. The learner
chooses the samples, counterexamples, probes, reuse and termination.
It cannot rewrite the search procedure. This differs from
[Reader 88](../self_expanding_compass/recursive_semiosis/REPORT88.md)
where every possible starting sample had an accessible restart.

## What counts as a wall

An instrument is a recipe with one unknown sample. Depth counts the
combination steps that act on that sample along its path to the lamp.
The grader lets every conceivable shallower rival use *any reachable*
partner at zero preparation cost, even one the learner has never made.
It computes the minimum depth by working back from pairs with unequal
lamps through both argument positions. Every split cited in a chain
must be at that minimum, with a witness indistinguishable under the
previous tests. The replay independently generates all predicate layers.

A second step needs a verified first step as parent. We also rerun the
same search without accepting the parent's predicate or its complement
on reachable samples, including different spellings. A link fails if the
rerun finds an alternative separator or hits a cap. The grader implements
this intervention from outside. It proves dependence of this planner on
that distinction under the given budget. It does not prove no other
planner could form the child's recipe directly. Every probe can be
flattened into primitive operations. New probes expand the learned
repertoire within the original physical interface.

## The strongest trace

In sparse12, index 1, the learner had five reachable states. Write
F(X,Y) for a combination and L for the lamp.

1. Both U = F(a,a) and b were dark. The learner found that
   P(X) = L(F(X,a)) separates them. The fresh start had spent 7 readings.
2. V = F(b,U) and b still agreed. No single application with *any*
   reachable partner on either side distinguishes them. The Compass
   built Q(X) = P(F(U,X)). It now had a separator after 169 cumulative
   readings. The old sample U became an ingredient in a new instrument.
3. A sibling probe, also built on P, appeared at 542 readings. It was a
   second branch at depth two, not a third wall. The resulting five-state
   table was correct on every finite recipe. Local checking continued to
   2,843 readings and 57,566 operations before the learner stopped.

The continuous run first made P in dense8, index 1, which later hit its
cap. It reused P on this world and produced the same children at 293 and
740 readings. Total cost here was 3,147 readings and 61,760 operations.
Removing just P from the inherited list still allowed both splits
(3,215 readings, 66,842 operations). Blocking its behavior even on
rediscovery lost both splits (86 readings, 528 operations). This extra
intervention is separate from primary scoring.

**Scoring caveat.** The primary live score starts new chains at the bare
lamp and gives no fresh invention credit for inherited roots or their
descendants. Its longest strict chain is one across all attempts and
zero among globally correct runs. The replay above shows a functional
two-step dependency with an inherited root. The fresh-start two-step
score occurs in only one globally correct world. Incomplete models do
not count as successes.

## Costs and failures

Each fresh panel contained 16 worlds in a fixed sequence. The live learner
kept its probe library even after failures. Reuse required new evidence.
Indices in the JSON are zero based. No world was removed for low reachability.

| Fresh panel | Persistent exact | Fresh start exact | Flat exact | Persistent cap | Persistent wrong |
|---|---:|---:|---:|---:|---:|
| Dense 8 | 0 | 0 | 0 | 15 | 1 |
| Sparse 8 | 16 | 16 | 12 | 0 | 0 |
| Sparse 12 | 12 | 12 | 11 | 2 | 2 |
| Total | 28 | 28 | 23 | 17 | 3 |

The same 28 worlds passed in both recursive arms. Of those, 17 needed
only the original lamp. The flat control can use every one-step context
with stock partners. It got 23 of those 28. In the separate exhaustive
three-state census, both fresh and flat got 216/216, costing 44,850
versus 8,658 readings and 376,668 versus 40,476 operations.

| Fresh arm | Lamp reads | Combine and undo | Cumulative query text bytes |
|---|---:|---:|---:|
| Persistent | 482,778 | 10,048,220 | 10,530,998 |
| Fresh start | 454,259 | 9,484,952 | 9,939,211 |
| Flat | 2,787 | 17,966 | 20,753 |

All caps here were the 25,000 reading limit. Exact closure was expensive.
Transfer raised total reads by 6.3% without improving external coverage.
The library finished with 30 programs (198 text bytes), reusing 102 of 132
promoted probes. Query text excludes interpreter objects and lookup overhead.
No CPU or byte-level efficiency claim. Primary fresh-panel parent removals
cost an additional 25,000 live and 150,148 cold reads, 455,126 and 3,138,466
operations respectively. The full-table independent grader, its semantic
filter and reruns are offline. These tests make no claim against an oracle
given the finished program list.

To grade all recipes, the verifier closes pairs of real and predicted
states from the two stocks under combination. A lamp disagreement gives
an explicit counterexample. Agreement on the entire closure proves the
claim by structural induction. The second implementation checks successful
models by a map respecting both stock labels, every reachable combination
and lamp output. Each completed wrong model has an executable failing
recipe. A budget stop yields no model.

## The invariant that can generate a challenge

For a fixed right ingredient Y, repeating X → F(X,Y) must eventually
return every sample to itself. The operation is a permutation of a finite
set. On the reachable part, equality under **every future experiment**
is preserved when another step is added. Some positive power is the
identity even before quotienting, so the induced operation on observable
classes must also be a permutation. An apparent merger in raw labels can
be harmless. A merger of two distinct predictive classes cannot be exact.

That yields a challenge without a supplied depth. Find two different
predictions that a proposed update permanently merges. Reapply that same
update to both samples and read their distinguishing test. Even if the
first step really hides the difference, it must recur at some common
positive return time. If the initial predictions were already wrong, the
initial comparison itself exposes the error. A resource cap can prevent
seeing the return.

In dense8 index 0 the learned model forecast permanent darkness after
applying b once to a. The true sequence returned to light on application
eight. I derived this check **after** the experiment. It flagged one of
three completed errors in the live arm, two of four cold and 19 of 25
flat, with zero flags on correct models. It made no decisions in training.
The other two live mistakes satisfy reversibility. This is a necessary
condition, not a completion certificate.

## Why local exhaustion cannot settle the goal

There is no universal finite recipe-size cutoff if the hidden size is
unbounded. Put a on a cycle of length d and let b be an isolated fixed
point. Only right ingredient a advances the left operand one step on
the cycle. All other right ingredients act identically as the identity.
The lamp recognizes a alone. Compare with the same construction at d+1.
For any recipe with fewer than d operations the two worlds agree. Induct
on the recipe. Its value is either b or a position advanced by at most
its number of operations. No wrap is possible and the right child's
lamp tells whether to advance, identically in both worlds. Repeating
the advance d times separates them. This concerns the total recipe
budget, including partners. The 129 versus 130 example outlasts the
128-operation cap. The family does not rule out variable stopping on
particular systems or a guarantee with a known size bound.

## Handoff

The [previous challenge](challenge.md) treated an indistinguishable pair
as a reason to investigate. Here the learner also makes both sides of
the experiment. The new limit is deciding which predictions to attack
before declaring its search exhausted. The strongest new question is
whether a learner can discover a violated conservation law and turn it
into a challenge without being handed the return test. Compare with
the direct return test and keep cases where the wrong model is reversible.
Preserve the library and original caps for replay. Do not tune on these
worlds. The persistent goal remains open.

OpenCode Go DeepSeek Flash assisted with exploration, verifier designs and
fresh review. The coordinator supplied the mechanism and independently
checked the results. A suggested two-state counterexample failed because
a single stock product already separates its alternatives. The cycle
family above has the required indistinguishability. Primary scoring
treats the original lamp as given and requires ablation only for learned
parents. Reused probes do face a fresh split test. The reported maximum
is a witness, not a typical depth or a claim of autonomous science.
