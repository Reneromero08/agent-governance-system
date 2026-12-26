# What can the Compass learn by replaying a failure?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns

**The reader could use a failure on one action to design a cheaper
test of the next action.** On the final bank it made 4,471 correct
decisions, nine abstentions and no mistakes in 4,480 simulations.
It used 15.51% fewer packets than a reader that stopped a sweep as
soon as it saw a failure. The direction it learned could change from
panel to panel.

This depended on sharing the same wiring **within** a panel. Changing
the wiring separately for each action led to 228 mistakes, including
105 with no warning. The reader cannot establish the sharing assumption
from a single action.

The first, more restrictive study exposed a separate failure. A
policy that scored well on average detected just **one of 320**
cases where an extra action would actually help. The replay studies
introduced more control over the random trials. Their success depends
on this change in what the experiment permits.

## A decision you can follow

An action faces eight possible paths of three yes or no replies.
A low action usually loses on two of them. The reader can submit
a packet of four commands, each a change to a hidden random starting
word. A fresh start makes each individual path fair. The commands
let the reader choose relationships between trials. Each order
returns four binary outcomes. Neither the hidden start nor the
transformation of the commands is disclosed.

The first panel of [run 141](transfer.jsonl) had the following losses.
The last column is only available to the evaluator.

| Action | Commands paid for | Observed losses | All losing commands |
|---|---|---|---|
| A | 0, 1, 2, 3 | 0 and 2 | 0 and 2 |
| B | 0, 1, 4, 5 | None | None |
| C | 0, 1, 4, 5 | 1 | 1 and 3 |

The losses on A differ by flipping the middle bit. Within this
panel, any other pair of losses must also differ by that bit. The
possible pairs are (0,2), (1,3), (4,6) and (5,7). The next packet
selects exactly one endpoint of each pair. Its four successes on B
certify that B is perfect. Its failure at 1 catches C. A second
packet on B would have been redundant.

The following panel had a different direction. The local reader
discarded the previous rule. It eventually recommended the useful
upgrade after 43 packets. The reader reusing earlier calibration
recommended against the upgrade in 14 packets, without raising an
alarm.

## Task and scoring

In the [previous study](../asking_for_help/README.md) three first
actions partitioned eight candidate rows, one hidden middle split
followed, and a final action split the survivors as evenly as possible.
A repair exposes the missing memory entry. It succeeds if a row
matches all three replies. We use the same decision trees. Earlier
we supplied exact score histograms. Here the reader purchases noisy
experiments with the panel held fixed during one request.

The first two studies reuse eight archived middle columns, one for
each three-bit profile of high and low actions. A high action repairs
on eight of eight paths. A low one repairs on six. Each population
contains four distinct profiles drawn from eight. The evaluator tests
all 70 populations with 64 replicates each. A new panel samples one
of the four uniformly with replacement. Labels and paths are private.

On future panels a partner can recommend the best of two agreed
actions. Would paying to offer a third improve the expected return?
The larger menu helps exactly when **each action is the only perfect
choice somewhere**. If a particular action is never uniquely useful,
the pair excluding it is sufficient. All three singleton profiles
must therefore be present. Five of the 70 populations satisfy this.
In those cases every pair gives up two of 32 paths. The standing
fee for adding a choice is one of 32, making both decisions strict.

A separate scoring rule values a correct recommendation at +1, a
wrong one at −9 and deferral at zero. Each packet costs 1/160 and
contains four attempts. The limit is 72 packets. This measures the
value of diagnosis at a specified price. Changing the loss function
or the prevalence of useful upgrades can change the ranking. Every
interval below uses 10,000 paired resamples of full replicate blocks,
each containing all 70 populations.

## Study 1. Independent attempts

[Plan](PROTOCOL.md) · [Outcomes](results.json) · [Integer audit](audit.json)

The buyer sees whether any of four independent attempts failed on
each requested action. Actions in the same menu share a panel but
get independent paths. Requesting another menu resets the panel.
The [model](buyer.py) starts with uniform mass over the 70 supports.
It knows the two possible success rates, the support size and the
noise law. It has no answer table for the current population. A low
action passes a packet with probability 81/256. The buyer chooses the
subset giving the largest expected reduction in variance of the
upgrade indicator per packet. It answers at 99% posterior confidence.

| Available requests | Correct | Wrong | Deferred | Mean packets | Net score |
|---|---:|---:|---:|---:|---:|
| Any subset | 3,189 | 17 | 1,274 | 44.92 | 0.397 |
| Singles only | 2,118 | 13 | 2,349 | 53.15 | 0.114 |
| Singles or pairs | 2,338 | 21 | 2,121 | 52.65 | 0.151 |
| Always all three | 3,130 | 16 | 1,334 | 46.54 | 0.376 |

The overall score passed both criteria. The gain against singles
or pairs was 0.246 (95% interval 0.218 to 0.276), and against always
testing three it was 0.021 (0.007 to 0.036). Every adaptive run
started by buying all three. Among the 320 useful upgrades the
buyer recognized one, missed 17 and deferred 302. All 17 mistakes
occurred in this small group. On the original hard positive family
it made no correct decisions, five mistakes and 59 abstentions.

The [independent reconstruction](audit_packets.py) checked the
potential outcomes and 559,773 steps with integer likelihoods.
The exact observation laws separate the 70 populations into 33
classes with singles, 69 with pairs and 70 with triples. These
counts describe unlimited knowledge of the available laws. They
do not measure success at a finite budget.

### Why sharing randomness changes the question

[Packets.lean](Packets.lean) proves the original two families have
identical likelihoods for every adaptive sequence of requests of
width at most two in the independent experiment. The common
denominator at every step depends only on the requested menu.
A third action exposes an event with positive probability in
one family and zero probability in the other.

There is a second way to break the tie. In the original chart, take
one attempt at B and one at C on a common panel. Each still fails
with probability 1/8. The [joint results](geometry.json) differ.

| Randomness used for B and C | Both fail in family 1 | Both fail in family 2 |
|---|---:|---:|
| Independent answer strings | 4/256 | 4/256 |
| Same answer string | 2/32 | 0/32 |
| Flip only the last answer for C | 0/32 | 2/32 |

This is a selected exact control on the archived columns. The new
instrument changes which events coincide. Using an independent reset
removes the signal. The higher-order obstruction for score summaries
remains intact under its stated observation rules.

## Study 2. Learning a repeatable test

[Plan](REPLAY.md) · [Outcomes](replay.json) · [Controller](search.py)

The reader can now choose four related trials, see the outcome at
each command, keep the current panel for the next action, and pay
for four more trials at the same origin. It keeps all supports
consistent with the identified profiles. The [question trees](search.py)
minimize expected action tests for each transition. The number of
packets needed for an action varies. This is a different controller
and access model from Study 1.

Each action starts from its own uniform word. Within one reader's
chart, every command is transformed by an unknown invertible linear
map over binary vectors, then added to that word by XOR. Differences
survive a change of origin. The eight physical panels have at most
two possible nonzero directions between losing paths. We supplied
this bound. The actual directions are hidden. The reader initially
tests all eight paths, records a direction after observing two losses
and searches for a packet that separates both directions once it
has seen two. It pays for calibration. The informed comparison receives
the directions at the outset.

| Stable wiring | Correct | Wrong | Deferred | Mean packets | Useful upgrades recognized |
|---|---:|---:|---:|---:|---:|
| Learned directions | 4,449 | 0 | 31 | 21.28 | 312/320 |
| Stop a sweep at first failure packet | 4,437 | 0 | 43 | 20.57 | 305/320 |
| Full eight-command sweep | 4,363 | 0 | 117 | 25.51 | 297/320 |
| Given both directions | 4,475 | 0 | 5 | 13.04 | 317/320 |
| Original independent buyer on fresh draws | 3,203 | 27 | 1,250 | 44.33 | 0/320 |

The replay criterion passed. The reader learned both directions in
2,643 runs. Its mean net gain over the original buyer was 0.476
(0.458 to 0.496). The cheaper early sweep was competitive. The
learned reader spent 0.71 more packets on average and its score
difference was −0.0018 (−0.0042 to +0.0008).

Redrawing the map on every panel caused 199 mistakes. Stopping on a
contradiction in a compressed packet reduced that number to 52 but
cost 1,271 abstentions. A missed pair can look just like a perfect
action. This motivated the local rule.

## Study 3. How far does one calibration travel?

[Plan](LOCAL.md) · [Outcomes](local_results.json) · [Local rule](local.py)

The last study uses fresh charts on every panel and all 70 balanced
middle splits. The evaluator samples a balanced realization of each
selected profile afresh. There are 64 ordinary splits and six in
which one action loses on four paths. The latter always leave two
perfect actions, preserving the upgrade criterion.

On an ordinary panel, a low action loses on a pair of paths. Whenever
several actions are low, they share one difference. A common invertible
map and separate origins preserve this property. Start with commands
0 through 3 on each action until the first low action is found.

* One loss in the first four means the first four already separate
  the two endpoints. Every translated pair in that direction is
  separated by the same four commands.
* Two losses reveal a direction. Select one endpoint from each
  possible pair. If the first four succeeded, the reader must buy
  the second four before it can make this inference.
* When four paths lose, no other action can lose on this panel.
  A packet of four may expose only two of them. Either way the
  later actions are perfect.

After the first low action, a single packet per remaining action
suffices. At the next panel the reader discards the calibration.
It still keeps what it has learned about the population.

| New wiring on every panel | Correct | Wrong | Deferred | Mean packets |
|---|---:|---:|---:|---:|
| Calibrate locally | 4,471 | 0 | 9 | 17.40 |
| Stop each sweep early | 4,440 | 0 | 40 | 20.60 |
| Carry directions across resets | 4,264 | 215 | 1 | 16.82 |
| Carry and stop on a warning | 3,069 | 62 | 1,349 | 15.42 |
| Local rule, independent map for each action | 4,250 | 228 | 2 | 15.43 |

The local rule recognized 317 of 320 useful upgrades and 4,154 of
4,160 cases where two actions sufficed. Against the early sweep it
saved 14,311 packets, or 57,244 individual attempts. It spent less
in 3,954 paired runs, tied in 526 and spent more in none. Its net
gain was 0.0269 (0.0245 to 0.0294). The local test passed. Its
success is conditional on the common map. In the last row, 105
wrong decisions raised no warning.

## A general limit on designing an instrument

Draw an edge between each pair of commands that could both be
the losing paths. A half-size packet must take exactly one endpoint
of every edge. For any one nonzero difference the edges already
partition the space into disjoint pairs. Taking both endpoints of
one pair would mean missing another.

[Cover.lean](Cover.lean) proves the binary coloring criterion for
arbitrary sets of XOR directions. A coloring that changes at each
allowed step exists exactly when **no odd sequence of allowed steps
returns to its starting point**. An odd return would require a
command to have both colors. In the other direction, choose an origin
in each component and color by parity of the number of steps from
that origin. Consistency makes the color independent of the path.
The packet can take one of the colors. The proof of existence uses
classical choice. The small finite search is constructive.

For example, directions 1, 2 and 3 create a triangle because
1 XOR 2 equals 3. Four commands cannot cover those edges. The
[finite enumeration](geometry.py) finds the minimum over all 127
nonempty direction sets on the eight words. Of these, 63 admit
four-command packets, 63 require six, and one requires seven.

The [previous cube](../asking_for_help/Edges.lean) encoded alternative
joint score tables. Here the vertices are commands the observer can
issue. Both constructions ask whether choosing one endpoint of
every edge is consistent. That is a concrete connection between
describing ambiguity and designing an experiment. The examples
do not establish a universal geometry for all knowledge.

## Reproduction and limits

These are simulations. The previous measurements provide the eight
columns. Fresh panel draws, paths, starts and coordinate charts are
generated in software. The last bank additionally synthesizes all
balanced splits. [Source](source.py) reads each event bank through
a reversible XOR loan with a cleared meter and equal pre/post SHA-256
digests. The three receipts cover 4,193,280, 5,806,080 and 2,580,480
bytes respectively. No new hardware readings are claimed.

[Local.lean](Local.lean) checks the balanced family, exceptional cases,
translation rule, first-packet implication and existence of packets
handling two directions. Python checks 420 panel and final-order
combinations and 2,193,408 later-action cases under 168 maps.
The [trace audit](verified.json) reconstructs the 42 decision trees,
the purchased replies, transitions and costs for 885,517 replay
packets. The [proof record](proofs.json) uses FormalGen's static audit
and statement locks with a direct Lean kernel run. Neither Lean nor
the finite audit gives a performance guarantee on other generators.

Use Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on PATH and the Lab's
FormalGen package. From this directory run

```sh
python3 -B run_sampling.py check
python3 -B run_sampling.py audit
python3 -B run_sampling.py replay
sha256sum -c SHA256SUMS
```

Check repeats the scoring, geometry, proofs and 15 tests. Audit adds
the integer posterior and trace reconstructions. Replay also
regenerates every trial, purchase and decision and compares the
bytes with the frozen records. The protocols, including the two
follow-ups, were fixed locally before their respective evaluations.

## Next step

Can the observer detect the boundary of a shared calibration before
trusting a perfect-looking result? Test hidden changes between actions
and charge for a second independent check. Include a pair of worlds
that produce the same initial evidence and require opposite decisions.

carrier: catalytic_tape
geometry: shared differences of failed paths and attainable tests
tape-native loop: borrow, measure, restore, calibrate within a panel and repeat
repro: python3 -B run_sampling.py check
hardware dependency: none
