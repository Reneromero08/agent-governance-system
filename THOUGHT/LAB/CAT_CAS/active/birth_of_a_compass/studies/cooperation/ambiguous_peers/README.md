# Every pair can be told apart, yet the first question can be impossible

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting

**A target may now give several possible signals to the same observer.**
The Compass still needs to track an ordinary target on just one honest
path when its private stock is at the minimum. To make this safe, it
checks every still-possible rival before taking a branch that would
leave that rival behind. [Lean](Ambiguous.lean) verifies the reduction
in both directions for every finite fault allowance and every stock
vector in the model.

## Try to split these four targets

A line means two targets might produce the same letter. A binary
question whose answer must be independent of the hidden wiring has
to give both the same answer. That constraint travels along a path.

| Arrangement | Observer 1 shares letters along | Observer 2 shares letters along | Minimum at one fault |
| --- | --- | --- | ---: |
| Triangle and isolated point | AB, AC, BC | AD, BD, CD | 20 |
| Path | AB, BC, CD | AC, AD, BD | 21 |

In both rows every pair can be separated at exactly one observer.
Each target has three possible letters at each observer. Each observer
has nine exterior letters. The two observers themselves are also
possible targets, and every target has a private bit to identify.

* In the first row, observer 1 can ask whether the target is D. With
  D gone, observer 2 can ask questions that distinguish A, B and C.
* In the second row, observer 1 must give A, B, C and D the same
  answer. So must observer 2, along the path C-A-D-B. Whatever
  questions identify the observers, neither can start dividing the
  four ordinary targets while all four require an honest path.
  **One extra copy at D lets the Compass check D separately.**
  Then observer 2 can separate B from A and C, and observer 1 can
  separate A from C.

The extra copy buys the right to exclude a target before using a finer
question. The same operation matters after a false reply.

## What happens when the answer lies

In the triangle case with D actually present, one faulty answer says
D is out. The earlier controller immediately asks observer 2 a question
about B. That question gives different answers on different possible
letters from D. The controller has already lost its wiring guarantee.

The new controller asks D directly. A yes reverses the tentative branch,
then checks on A, B and C rule them out. D's private bit is recovered
within the original 20 copies. The [record](results.json) contains the
two traces under `four.examples.11.witness`. The earlier controller was
designed for a single fixed letter per ordinary target.

## What held up

| Fault allowance | Cheaper arrangements | More expensive arrangements |
| ---: | ---: | ---: |
| 0 | 6 at 8 copies | 58 at 9 |
| 1 | 52 at 20 copies | 12 at 21 |
| 2 | 52 at 32 copies | 12 at 33 |

These are all 64 labeled graphs on four ordinary targets paired with
their complements. All twelve expensive arrangements at one and two
faults are paths. The clean case has less spare room after testing
the observers. Only disjoint pairs and their complements fit the
cheaper price there.

For larger complementary graphs the same argument connects the price
to a familiar graph problem. Remove the fewest targets needed to
eliminate every **induced four-vertex path**. What remains is a
[cograph](https://arxiv.org/pdf/2104.07852#page=2). With enough stock
after testing the observers, each target removed this way costs exactly
one additional copy. The [audit](AUDIT.md#when-the-graph-gives-the-price)
gives the bound and distinguishes the 33,866 graph checks from the
physical runs.

## Beyond the four-target case

[Two ordered views](../../geometry/two_paths/README.md) drops the complementary
graph assumption. Even with just two possible letters per target
at each observer, the smallest obstruction can be arbitrarily large.
Two paths also give a direct way to count the extra copies required
when the remaining questions fit.

## Evidence and limits

* [Registered predictions](PROTOCOL.md) at `5e83d08a`.
* [Projected search and controller](resolve.py) with 295 purchases
  and 696,754 exhaustive target and fault assignments. The
  [early-commit control](validate.py) reached an unstable question
  in 184 of 16,272 assignments across 53 of 64 one-fault plans.
* [Direct physical search](direct.py) confirmed both matched prices
  at zero and one fault. The one-fault path required 767,857 cached
  physical states in that search and 500 in the projected search.
  The implementations use different search orders and pruning.
* [FormalGen](proof.json) checked 149 declarations, including 12 new
  ones. The theorem reaches an actual decision plan, including the
  initial screening and final private readout. The Python search,
  numerical counts and graph arguments have separate checks.

The model needs reliable calibration and distinct private markers.
The price counts installed single-use copies. Execution length and
computation time are separate. Search can still grow exponentially.
This is a finite calibration result for Q31 and Q34. A shared
description alone does not settle how agents learn that description.

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: live support intersections and recursively separable subsets
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
