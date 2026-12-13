# Can the Compass earn trust without a cap on errors?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_confidence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 stop on transferable evidence when sensor reliability changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic three-action cube with a noisy cyclic calibration channel

Follow [noisy calibration](../noisy_calibration/README.md) at
`aac5b090`. Carry the entire surviving family. Freeze before scoring.
Keep its 240 random packets, tasks, maps, offers and old optimal policy.
These are known cases with **new calibration trials**. Report the 173
that initially needed a decision separately. Do not train on trial
labels or reuse the earlier trial schedules. The original phase message,
public clock, codebook, two trusted matches and local star are supplied
as before. The new clock below belongs only to the calibration sensor.

## Questions

1. If the raw readings have identical laws for every dictionary, does
   access to relative cyclic position allow a recipient to make useful
   transfers without being told the phase origin?
2. Can it guarantee at most **1% probability of any incorrect release
   on one run**, for each fixed true dictionary, simultaneously over the
   move, the two forecast probabilities and full registration? The bound
   must allow looking after every reply, arbitrarily many false replies,
   and a changing probability of a true incidence.
3. What breaks if the sensor consistently describes a different map?

## Paired channels

Use seed 792313. Charge one fresh first token and one paid partner per
round for up to 192 rounds. Each first token u is uniform on 12 symbols.
A chart maps it to an edge. Of the other eleven tokens v, four are
neighbors, sharing an endpoint. Seven are disjoint. Fresh independent
clock positions z are uniform on 0 to 10. Hide a uniformly drawn origin
for each stream. In four consecutive positions starting at that origin
the integer weights of a neighbor and a disjoint token are 15 and 1.
In the other seven positions they are 1 and 9. Each row sums to 67.
Use independent draws conditional on the chart and clock. Report
relative positions only, subtracting the first tag modulo 11.

* **Clock** uses that law throughout.
* **Erased** keeps clock's exact u and v, replacing the positions by
  independent uniform tags. Show the analytic no-information result
  as well as this negative control.
* **Shift** changes the hidden origin by five positions after round
  64, without warning. Couple the random tokens, tags and sampling
  tickets to clock. The predictor still assumes a single origin
  over its training window.

Also replay the nominal observations under a counterfactual coherent
misreport. Where possible keep the physical offered edge identical,
change the true map to reverse the strict action and let the sensor
continue describing the nominal map. Count eligible cases, opposite
releases and abstentions. This is outside the guarantee.

## Reader

Start with uniform predictive weights. After each block of 32
observations, fit one predictive chart and origin by exact maximum
likelihood on at most the last 64 observations. Break ties by smallest
relative origin and then smallest dictionary index. Freeze the
prediction for the next block. A predictor is a suggestion for a
distribution. It cannot remove a map by itself.

For **each** dictionary d test whether the realized partner was
predictable inside its own group G (neighbors or disjoint). With
positive weights q(v) fixed before the reply, multiply that map's
evidence against it by

```text
|G| q(v) / sum(q(w) for w in G).
```

Start at one, round log2 increments down on a grid of 1/4096,
and permanently exclude a map on reaching 100. Verify rounding by
integer powers. Release a result at first agreement on that result
among the remaining maps. Never release on an empty set. Check the
true map separately in evaluation. The safety assumption is conditional
uniformity **within** the true groups given the past, first token and
tag, with a fixed true map. No restriction on the probability of choosing
either group. Prove the finite first-exclusion bound independently of
the data. No independence between repeated looks may be assumed.

## Comparisons and accounting

Compare against forcing the best joint chart and origin at each
32-round checkpoint, fitting all data through that point. Include
a second baseline that stops at a checkpoint when the posterior mass
for one move reaches 99%, under a uniform chart and origin prior and
the specified unchanging channel. Account for the likelihood of the
current offer given the packet. Include the round-zero posterior
and its forced majority decision. Break decision ties in favor of buy.
Report confidence withdrawals, wrong decisions, coverage and time
including abstention at 192. Count correct releases before a unique
map, prequential forecast losses or gains on calibration replies,
and sensitivity to origin change. Preserve adverse results. Compare
all observations in the fixed schedules even after release.

An exact proof about risk per run does not guarantee the same fraction
among answered cases. A controlled dependence on an engineered phase
tag does not establish a necessary physical role for oscillation.

## Next step

carrier: catalytic_tape
geometry: dictionaries partition each next reply into four neighbors and seven other symbols
tape-native loop: borrow sign bits, apply pi shifts, extract phase and readings, undo and verify
repro: python3 -B run_confidence.py check
hardware dependency: none
