# When is a less successful first search worth trying?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, seek a change invisible to incumbent searches and measure the value of an informative order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a two-draw finite identity model of partial search

**One finite witness gives a strict gain from deliberately choosing
a lower first-hit probability.** The expected gain over the best
policy starting with an immediately optimal action is 1/128 of
a hit across two draws. The choice depends on how long the hidden
source persists. This is a selected example from a developmental
search. It does not establish a benefit in a changing environment
or a learned ability to estimate persistence.

## What the previous searches cannot see

The [previous reader](../learning_which_comparisons_count/REPORT.md)
learned to count distinct five-input solutions. Its partial searches
were sensitive to the order of the inputs. In this experiment the
[generator](silent.py) reloads its frozen program and uses its small
identity model. Each hidden target is a set of five inputs. A partial
search loads some pairs and probes some triples, with a hit for any
disjoint union equal to the target. The target is hidden behind
the experiment interface. The decision maker sees only a hit or
miss. Exposing identity coordinates to it would disclose the answer.

The catalogue contains 64 combinations of the eight previous
orders and a fixed seeded shuffle. On widths 9 through 14, load
three fifths of the pair stream and probe one seventh of the
triple stream, rounding down. All actions at a given width have
identical costs. Each pays the full bill including visits after
a hit. There is no time or index side channel.

I supplied a way to generate indistinguishable candidate sources.
The [source packet](sources.holo) preserves both in a catalytic
transfer. Draw two targets that the original, learned and fixed
shuffled orders all find. Place them in both sources. Give each
source six other distinct targets missed by all three. At each
step the current source emits one of its eight targets uniformly
with replacement. A reader limited to the three familiar actions
will get a hit with probability 1/4 in either source. Even arbitrary
adaptive repetition of those actions cannot update the odds using
that feedback. This limitation is relative to these actions and
the available observation. A different permutation can distinguish
the sources.

## A concrete case

The system searched 1,000 constructed pairs per width and optimized
two decisions given the two candidate response distributions.
It knew the models and an equal prior. It did not know which
source was active. On 3,759 pairs the best fixed action was enough.
Another 2,239 allowed a gain from adapting the second step while
still choosing a best immediate action first. Two required giving
up expected reward on the first step for the best two-step score.
Both were at width 12. The procedure retained the first at each
width, with all counts. It did not retain every source pair.
There was no strict sacrifice among the other five widths.

On the retained pair at width 12, each draw costs 39 loads and
31 probes. Program numbers index the frozen catalogue from zero.

| Program | Hits of eight in A | Hits of eight in B |
| --- | ---: | ---: |
| Original, learned or fixed shuffle | 2 | 2 |
| 14, best immediate opening with optimal continuation | 5 | 7 |
| 29, best opening for a stable source | 3 | 8 |
| 12, recovery after a miss | 7 | 4 |

For a stable source the winning rule tries 29 first, repeats it
after a hit and uses 12 after a miss. A miss identifies A exactly.
A hit makes B more plausible, with probability 8/11. Program 14
would be more successful on the first draw alone, 12/16 against
11/16. Its best continuation repeats 14 after a hit and uses 12
after a miss. The feedback from 29 is more useful.

| Policy class | Total hits across 128 histories | Mean hits out of two |
| --- | ---: | ---: |
| Best fixed order | 192 | 1.5000000 |
| Best immediate opening with any continuation | 195 | 1.5234375 |
| Best unrestricted policy in the catalogue | 196 | 1.5312500 |
| Told the source before each action | 240 | 1.8750000 |

The controller uses a supplied exact optimizer. Each pair of
response counts p and q predicts first hits on 8(p+q) histories.
After a hit the source weights become p and q. After a miss they
become 8−p and 8−q. The reader chooses the second experiment that
maximizes expected hits under the corresponding weights. This
is planning with two known models. No new neural weights, raw
measurement channel or online change detector were added here.

## A negative control and an exact threshold

Let r be the probability that the source stays the same for the
second draw, otherwise it changes to the other one. The [independent
checker](check_game.py) compares all 65³ = 274,625 deterministic
policies on both stable and swapped histories. Each score is a
linear function of r. For r between one half and one, the three
lines on the upper envelope, in units of hits per 128 histories,
are

| Persistence region | Opening | Score |
| --- | ---: | ---: |
| 1/2 to 5/6 | 14 | 190 + 4r |
| 5/6 to 29/30 | 14 | 185 + 10r |
| 29/30 to 1 | 29 | 156 + 40r |

At the internal boundaries adjacent lines tie. At one half the
second source is independent. The best score returns to 192.
The lower immediate reward is worth accepting only above 29/30
for this fixture. The optimizer is given the persistence model
in this calculation. This threshold has no general status.

The [enumeration](trees.json) recomputes hits directly using the
inherited stream permutations and membership lookup. It checks
every opening against the controller and reconstructs the envelope
with exact fractions. [Lean](Switch.lean) checks odds preservation,
the two stable policy bills and the crossings conditional on
the enumerated lines. [FormalGen](proof.json) checks the kernel
and proof structure. It does not prove the Python enumeration
or independence of a real source. The [replay](run.py) reruns
generation and verification in separate processes.

Next, withhold the source descriptions and persistence. Let the
reader construct competing explanations from paid interactions
and decide when it has evidence for a probe. Test an independent
redraw condition, repeated layouts, unseen changes and fresh
binary measurement banks. The result here supplies a diagnostic
and a counterexample to greedy search. The selected witness and
its switch points stay out of training.

carrier: catalytic_tape
geometry: two possible sources represented by families of possible placements of the five active inputs
tape-native loop: carry the uncollapsed response family and write policy through borrowed bytes, reverse and check the digest
repro: python -B run.py check
hardware dependency: none
