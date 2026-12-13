# Can two ordinary readings replace a supplied link test?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks

Register before computing the result. The [previous experiment](../missing_link/README.md)
at `5b83762a` supplied a test of cross-loop adjacency. Remove that
instrument, every link disclosure and every prediction outcome from
training. Retain anonymous access and the two recovered cycle graphs.
Require fresh deployment words so that learning one particular word
cannot stand in for discovering a persistent connection.

## Access and controls

First check the obstruction. With just the old stationary sensors and
lag-two prediction outcomes, all interleavings give the same transcript
law. An additional **timing operation** is being supplied here. It
borrows the ability to wait from [active cadence](../active_cadence/README.md)
during calibration only. There is no claim that the stationary reader can
produce the missing observation by processing its old data.

A and B are identified undirected eleven-cycles. The hidden directed
motion around the 22-cycle is fixed across words. Give equal prior
weight to its 44 possibilities. One calibration row uses a fresh,
uniform eight-subset of high positions. Choose any A start, let zero,
one or two ticks elapse silently, and read its unnamed destination.
Independently read one named reference anywhere on the same word.
Both controls use the same 30/67 and 2/67 high and low probabilities
and independent sensor noise. Neither position nor the underlying bit
of the first reading is disclosed. Only the two replies cross the tape.
The second site is selected before either reply. No reverse switch,
outcome column, equality flag or landing name.

1. Enumerate this entire grammar of comparisons. Derive its likelihoods,
   verify them by counting words, and determine which clocks remain
   indistinguishable for each choice of delays. At the population level
   find the minimum number of distinct comparisons for a fixed panel and
   a worst-case adaptive panel that distinguish the undirected graphs.
   Count a population comparison as access to its exact distribution.
   No finite noisy observation certifies one such answer.
2. Quantify how early a paid deployment reading can have positive
   expected net value under the exact posterior of the raw sensor bits.
   Test all histories up to two calibration pairs and look for a
   three-pair witness. This test is separate from amortizing calibration.
3. Simulate eight independent panels, each covering every directed
   clock once in a private random order. Use NumPy default_rng with
   seeds [792350, panel] for order and [792351, panel, slot] for
   calibration words, independent control words and sensor noise.
   Share these draws across comparisons. Report nested budgets of
   32, 128, 512 and 2,048 fresh calibration pairs. Primary budget 512.
   Pass the paid observations through the dirty tape in blocks of 16.
   Reissue the same comparison within each block. Lock forecasts
   before scoring them against the physical charts.

## Selection and scoring

Construct comparisons from the hypothesized motion on both loops.
At each block prefer the one whose two possible coincidence classes
most nearly balance the current directed family by probability.
Use likelihood products, truncating normalized weights to a common
scale of 2²⁴ for selection and transfer. Prefer the first public
experiment in delay, start, reference order on ties. This is a
heuristic for splitting the family. It need not optimize ticket value.

Compare all delays, one only, two only, a fixed minimum separating
panel cycled in construction order, and all delays with the reference
drawn from an independent word unbeknownst to the estimator. Keep
the stationary-only and correct independent-word laws as nulls.
Predict that the all-delay policy will beat the two-tick and mismatched
controls at 512, and that one-tick access alone leaves a nontrivial
payoff ceiling even with unlimited data. Report adverse comparisons.

A second observer inherits only the public coordinates, model and
forecast, then works on **independent words** under the same clock.
It sees one ordinary hit or miss at each A site. It may pay for one
static B reading, then spend one unit on the eleven-unit one-tick
repeat ticket or decline. Each sensor draw, training or deployment,
costs 1/10,000 units. Timing and repositioning are unpriced. Charge
both calibration draws. Report incremental value given the eleven
initial readings, also subtract the full price of those eleven and
amortize training over 100 and 1,000 deployments. Declining the entire
project costs zero. Compare to knowing the full graph and knowing just
the forward A landings. Price every warm history and both sensor
replies under the actual chart. Average over training paths, with
a separate score for each panel. Report also top undirected graph
accuracy with uniform tie credit. No target outcome trains the reader.

## Next step

carrier: catalytic_tape
geometry: two named rings and a family of directed one-step traversals
tape-native loop: borrow, shift by pi, extract paid sensor bits, reverse and verify
repro: python3 -B run_landing.py check
hardware dependency: none
