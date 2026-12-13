# How many boundaries between primes does a reader need?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh lengths212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Secondary diagnostic, before inspecting the independent gas ratios.
Keep all 35 admissions and all seven sites. Add the fourteen missing
prefixes to the four primary rivals, so every length from 11 through
28 is present. Retain the original expanded weight box restricted to
the prefix under test, the same target padding and $10^{-5}$ tolerance.
A point forecast may lie outside that older box. Never move a bound
to accommodate the forecast.

The prime reader receives eleven public rounded weights. Use all
the [61-pair fit](REFLECTION212.md) estimates through 107 to compute
the 18 predicted finite products. Compare with the original predicted
wave ratios. All choices use rational squared errors of stored point
values. Freeze a table of best sites for every contiguous block of
lengths on every packet, including all singleton blocks. Resolve ties
by earlier site. The eligible action after a message depends on its
block and packet, without knowing the true length.

An ordered question is a cutoff $c$ asking whether there are more
than $c$ factors. It asks whether the next prime is present. A set
of $m$ such cutoffs creates $m+1$ ordered messages. Charge one ratio
after receiving the message. This is different from sending $m$
independent unknown bits, or paying for several sites.

* Score 25 and 27 as the two pre-existing cuts, testing inclusion
  of 101 and 107. Forecast the best common single cut by maximizing
  coverage of all lengths per packet, then worst separation over
  the entire group, then smaller cut. Report the same comparisons
  with no message and with exact length.
* Predict the smallest set of common boundaries sufficient to win
  everywhere, if possible. A bad singleton rules out every message
  about length. Otherwise an interval of lengths without a common
  site must contain a cut between its endpoints. Take the last gap
  of the earliest ending failed interval, then repeat beyond that
  gap. Save the disjoint intervals as witnesses. Also report this
  calculation restricted to packets passing the singleton test,
  disclosing all exclusions.
* Keep every failed or open comparison in the denominator. A
  rigorous impossibility on the specified boxes requires passing
  assignments against every site, possibly with different lengths
  inside the interval. Separate intrinsic failures from failed
  forecasts. Lower and upper tables bracket the geometry even if a
  cell remains open. The test of all lengths is exploratory.

carrier: catalytic_tape
geometry: ordered partitions of the length of a finite product
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh lengths212.py --check
hardware dependency: none
