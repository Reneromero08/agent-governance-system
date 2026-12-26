# Learning a connection without seeing where a step lands

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks

**The Compass built a phase test from two noisy readings.** In this
clock game the first observer can wait. The next observer cannot.
What transfers between them is a forecast of which positions are
neighbors, learned on different words from the ones used for the bet.

The [previous test](../missing_link/README.md) supplied an instrument
that answered a direct question about adjacency. We removed that
instrument. We supplied a weaker observation per trial and a new
control over timing. Both readings must come from the **same**
random word. The hidden wiring must persist from training to use.

1. Start at a named position on ring A. Wait zero, one or two ticks.
   Take a noisy reading. No one tells the observer where it landed.
2. Take an independent noisy reading at a named reference position.
   Both positions and the delay are chosen before seeing either reply.
3. Discard the word. Repeat with a fresh one.

Either bit in isolation hits with probability 2/11 everywhere. Both
hit together **7.35%** of the time when the landing and reference are
the same site, **3.11%** when they differ. On different words this
contrast vanishes. A pair supplies evidence about relative phase even
though the learner gets no position labels for the landing, equality
answers, hidden bits, or training rewards.

## The direction that is worthless alone

Two anonymous eleven-cycles admit 22 undirected ways of joining them
into a 22-cycle and 44 directed motions. With a one-tick wait the
first observer can learn what follows each A position. Two graphs
still agree. A two-tick wait reveals which way time runs around A,
but leaves every undirected graph equally likely. **Once the
one-tick landings are known, that same direction chooses which
of two different B neighbors came before each A.**

| Timing at calibration | Possible graphs left with exact response laws | Best expected value per use |
|---|---:|---:|
| Only stationary readings | 22 | 0 |
| Only two-tick waits | 22 | 0 |
| Only one-tick waits | 2 | 0.002717419 |
| Both delays | 1 | 0.004474701 |

These are exact population ceilings for one optional paid B reading
after eleven initial A readings. The table treats those eleven as
already available. The full accounting below charges for them too.
For exact response laws the minimum separating panel has **15**
fixed comparisons or **12** in the worst case with feedback.
These counts concern distinct comparisons whose joint probabilities
are known exactly. Every finite noisy transcript leaves every clock
possible.

The [shortest useful transcript](earliest.json) is a different
quantity. After at most two noisy calibration pairs, even the most
favorable initial A readings cannot justify one paid B reading.
Three pairs can suffice on a rare path. This says when a decision
can first change, without recovering the cost of training.

## What happened with noisy readings

Each entry below averages over eight panels covering all 44 directed
motions, with fresh random calibration words. Deployment is integrated
exactly over all possible new words and sensor replies. All-delay
selection favors a comparison that splits the current probability
as evenly as possible. It is a heuristic. The [fixed panel](population.json)
cycles through the 15 comparisons. The independent-word control gives
the learner a reference from another word without warning it.

| Calibration scheme | Correct top graph at 512 pairs | Value at 128 pairs | Value at 512 | Value at 2,048 |
|---|---:|---:|---:|---:|
| All delays | 56.34% | 0.000091350 | 0.002097765 | 0.004474701 |
| One tick only | 36.51% | 0.000260426 | 0.001596627 | 0.002682757 |
| Two ticks only | 4.55% | 0 | 0 | 0 |
| Fixed panel | 31.53% | 0.000027011 | 0.000379931 | 0.002758494 |
| Independent reference word | 4.89% | −0.000038017 | −0.000268440 | −0.000328011 |

Values use the same incremental convention as the first table.
Ties share credit. At 128 pairs, one tick alone did better. At the
registered 512 pairs the all-delay strategy beat the two-tick and
independent-word controls in each panel. In 39 of its 352 individual
paths the resulting policy had negative expected value. At 2,048
pairs the top graph was correct on 352 of 352 paths in this first
sample. This is an empirical result. A wrong model can turn
increasing confidence into losses.

## Learning when to stop paying

A reading costs 0.0001 units. The ticket costs one and pays eleven
on a repeat. Training uses blocks of 16 pairs at 0.0032 per block.
The next observer pays for all eleven warm readings in each use
and any additional B reading. Timing itself has no fee.

Suppose even being told the exact clock would improve the remaining
decisions by less than another block costs. Then it is safe in
posterior expectation to stop. [The stopping study](STOPPING.md)
checks that sufficient condition after every block. It can commit to
the leading graph's policy or decline. At the cap it has a fallback
using the forecast over graphs.

**Eight new panels, 352 new training paths.** The following returns
are per deployment, including training, every reading and ticket
costs. They are expectations on fresh words conditional on the
simulated training paths.

| Uses of a learned clock | Fixed 512 pairs | Fixed 2,048 pairs | Stop on evidence | Mean pairs used |
|---:|---:|---:|---:|---:|
| 1 | −0.101402 | −0.406261 | −0.112470 | 569.9 |
| 100 | −0.000026 | −0.000757 | **0.001589** | 878.2 |
| 1,000 | 0.000896 | 0.002929 | **0.003143** | 1,008.1 |

For 100 uses the rule stopped early in 348 of 352 cases, improved
on both fixed plans in all eight panel averages, and lost money
on 16 individual paths. The exact posterior bound protects the
value of further sampling under the model. It does not guarantee
a correct graph or a profit on an individual path.

**For a single use, decline before starting.** The registered stopping
rule loses money on every one-use path. A separate [one-block
bound](METHOD.md) proves that no admissible strategy buying a first
block can pay for one use. Knowing when further measurement cannot
help is weaker than knowing when to begin.

## Did it just buy a better average length?

A [subsequent control](MATCH.md) used the same eight new panels.
It kept the decoder and the complete training-length histogram,
but crossed each path with each observed length. Every reader still
gets the actual replies up to the assigned time.

| Net per use | 100 uses | 1,000 uses |
|---|---:|---:|
| Stop on this path's evidence | 0.001589 | 0.003143 |
| Independent time with identical mean fee | 0.000510 | 0.002343 |
| Independent time within the same directed clock | 0.000689 | 0.002493 |
| Best single length in hindsight with this decoder | 0.000872 | 0.002972 |

At 100 uses the gain over independent timing is about 0.001079 per
use. The lengths alone cannot account for it. This comparison is
exploratory and reuses the test panels. The fixed-length entries
above it use the original mixture decoder.

## Evidence

* [Registration](PROTOCOL.md) at `fa0d8af5` and [locked
  forecasts](frozen.json) at `dba2a594`. [Original results](scores.json)
  and [stopping specification](STOPPING.md) at `1ed19dbd`.
* [Held-out choices](followup.json) at `76ac67ea`, [prices](stopping.json)
  and [timing control specification](MATCH.md) at `919ffd3d`.
  [All timing controls](timing.json).
* [Derivations and limits](METHOD.md), [independent audit](audit.json),
  [Lean](Landing.lean), [FormalGen receipt](proofs.json).

From this directory with NumPy 2.3.5 and Lean 4.35.0 on PATH.
The last command adds a second kernel pass via FormalGen and requires
a writable managed disk Scratch directory in TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_landing.py check
python3 -B run_landing.py check --formalgen
```

## Next step

Can the learner decide whether it is worth starting before spending
the first block, and whether the two readings still come from one
word? The current stopping guarantee assumes the model is correct.
The independent-word control is a warning against applying that
guarantee blindly.

carrier: catalytic_tape
geometry: two named rings and a family of directed one-step traversals
tape-native loop: borrow, shift by pi, extract paid sensor bits, reverse and verify
repro: python3 -B run_landing.py check
hardware dependency: none
