# Can the Compass learn online when to trust a map of exceptions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B online.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Registration before measurement

Follow the [partial trust experiment](../partial_trust/README.md)
at 4bfc93e7. Its sensor journal has SHA-256
`f897251c57d954316984ba0de79e57d24ae55a90fa2ea25bead585dc8dee2a41`.
Test its post-hoc location diagnostic prospectively. Supply a family
of forecasts and an update algorithm. The learner must choose how
much location information to use before seeing the next answer. The
test asks separately whether it can track useful structure and whether
this improves full-stream forecasts.

## Fresh paired switches

Use the previous plan and experiment generators at stream IDs
800..831, with the same 96 tape templates. New tape seeds are
2100000000 + 10000*i, using the previous offsets by local stream.
On every sensor show 48 of 64 sites, then sell just one uniformly
random comparison on the 16-site face. Keep 256 conditional restarts
per site and the 144 vote threshold. Count incorrect and undecodable
votes and require complete correct decoding for the pairing check.

Warm up for 16 sensors on rule A with the previous signed-copy learner.
Freeze its highest signed rule as the reference. Retain any miss.
In the remaining 80 sensors the coherent world follows rule B from
the same plan. Its twin permutes B's signs independently within the
two A sign classes on each sensor (zeros first, ascending inputs,
NumPy default_rng seed 2200000000 + 1000*s + i). Only after forming
both faces draw j from seed 2300000000 + 1000*s + i. Use j in the
coherent world, its image in the twin. Both sites are uniform, A's
correctness and the purchased bit coincide. The site can differ.
Keep the same common evidence and purchases for all forecasts within
each presentation. The observer never sees the paired world.

Draw two change indices uniformly from 39..45 and 65..71 inclusive
using seed 2400000000 + s. In the first primary history present
coherent, shuffled, coherent across the resulting three segments.
Reverse these roles in the paired history. Include all 80 sensors
per history in primary scores, with no hints, pauses or resets at
changes. Include three separate controls, always coherent, always
shuffled and fresh fair choices of coherence per step (the next 80
binary draws from the change RNG, one for coherent). These controls
are explanatory. Every arm starts its own copy of the same warmup.

## Decision rule

Use the prior partial-trust learner on each arm, updating its 96
signed rules and 16 reliability levels exactly as before, independent
of how strongly the selector uses its map. Let p_j be its probability
of the reference sign at site j. Let m be the mean of p, d_j=p_j-m
and V the mean squared d. Clamp means clipping to [0,1].

Before the current purchase, choose w using past paid evidence only.
Issue probabilities m + w*d_j of agreement at each site. This keeps
the predicted overall reliability fixed. At w=0 all reference signs
have the same reliability. At w=1 the original map is used intact.

Start G=D=0. Freeze w before each measurement. Then use just the
purchased bit x of agreement at j to update the next decision.

```text
w = clamp(1/2 + G / (2*(D + 1/16)))
g = (m-x)^2 - (p_j-x)^2
G <- 3*G/4 + g
D <- 3*D/4 + V
```

The previous gain identity gives the sampled improvement of the full
map over its mean. The blend's average improvement has the form
w*gain + w*(1-w)*V. The rule maximizes the discounted estimate with
a quadratic penalty (w-1/2)^2/16. The discount and penalty are design
choices. Do not fit them on these outcomes. Use exact underlying
posterior weights. Round p to the nearest billionth before calculating
the selector, then w to the nearest 1/65536 for prediction (ties up).
Carry G and D exactly. No labels, future views, counters of changes,
unbought answers, full scores or matched partners enter the selector.

Compare fixed w=0, 1/4, 1/2, 3/4 and 1. Also compare the same rule with
no discount, a rule using only current map variance w=4V, and the
previous separate rate-only learner. Report the best single constant
weight fitted in hindsight to the whole primary evaluation as an
unavailable retrospective comparator. Use common observations.

## Endpoints and limits

Score Brier error on all 16 positions before purchase (lower is
better), forced accuracy with ties to sign one, and coverage and
wrong decisions at 90% confidence. Measure actual map gain on all
sites and its paid estimate. Score direction prospectively by comparing
w to 1/2 against whether the full map beats its mean on that sensor.
Report each sign separately, split weight ties evenly and exclude
zero gains from sign scores. Report comparable unconditional frequency
and controller behavior in the independent-switch control.

1. Tracking requires a mean weight at least 0.20 higher on coherent
   than on shuffled sensors late in a segment (after its first 12
   purchases), positive gaps in at least 24/32 streams, and a mean
   of the two sign accuracies above 55% across **all** primary sensors.
2. Forecast improvement requires lower pooled Brier and strict wins
   in at least 24/32 streams versus each of always full, always mean
   and fixed half. Report every comparator whatever the outcome.

Report the first four readings after each switch, performance at
mature ages and delay to three consecutive weights on the new side
of 1/2 (third update counted at its next forecast, within segment).
Censor at the next boundary. Attribute paired wins to streams. Treat
sites, shared templates and mirrored histories as dependent.

Check causality, coupled signs, the arithmetic and all performance
endpoints independently. Replay from the recorded comparisons. Check
finite identities in Lean and link the measurements through FormalGen.

## Next step

carrier: catalytic_tape
geometry: online shrinkage of site-specific deviations from mean reliability
tape-native loop: borrow, compare, restore, forecast, audit one site and update for the next sensor
repro: python3 -B online.py --check
hardware dependency: none
