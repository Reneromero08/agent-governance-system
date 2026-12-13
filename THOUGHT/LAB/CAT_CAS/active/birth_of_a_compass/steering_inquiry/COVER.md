# Can an observer preserve enough different routes to an answer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels

This is a second experiment after the [forecast test](PROTOCOL.md).
The original scrambled comparison failed. In that bank the exact fair
optimum was 268 expected repairs over 632 trials. Using only the present
panel, we tried maximizing the sum of the two capped branch sizes,
then breaking ties three ways. Preferring a larger smaller branch gave
267.875 expected repairs. Local order alone and preferring the smaller
minority both gave 267.8125. Local order alone gave the best realized
scrambled result, 287 of 625. We select by the fair expectation and
carry only the more balanced rule to the new test.

```text
6d7bbc5a1256b4df2f7fe99e13e80b0d746cd5ae169d1ad4b4a30e132a64fce9  results.json
1fd3359342ef463a6c73679a1ae5b12d0bbb18a2f813b4f5a344f6b212f40925  Paths.lean
```

## Choice rule

With r purchases remaining, record all rows that could supply the sole
missing comparison pattern in t steps for t from 1 through r. Each row
at that deadline accounts for 2^(r-t) of the 2^r possible answer strings.
Several rows can claim the same string. For each site send each claim
to the side whose answer would keep it feasible. Cap each side at
2^(r-1). Maximize the sum after capping, then the smaller capped side,
then choose the lowest local site. This **cover** policy sees only past
comparisons, the missing word and the current public columns. It has no
probability model or foresight.

Test a second rule **switch**. If the fitted model gives the persistent
row hypothesis more than half the posterior mass at entry, use the
original forecast chooser throughout that challenge. Otherwise use
cover throughout. No regime flag enters either rule. Compare with
the original forecast, equal and split rules and exact uniform site
choice. Use one purchase per panel for up to four panels. Check that
permuting rows, sites and local sign conventions carries the entire
set of best cover actions to the corresponding set in another chart.
A deterministic tie by local name need not be shared.

## New measurement and outcomes

Freeze this note and the new policy source before measuring streams
3400 through 3783, seed 5400000000, same stride and sensor templates.
Use the three arms, first single gap from 28 through 60 and panels 92
through 95 as before. Keep the original five kernels as one group.
Test a separate transfer group with four new veto schedules. Use ages
0 through 5, ages 1/4/8, ages 0/1/3/5/7/9, and only age 9. The observer
is given no ages and no schedule identifiers. Freeze actual decisions
before scoring. Keep all schedules from a stream together and repeat
the original paired bootstrap with seed 5500000000.

The **primary** question is how close the new causal choice comes to
the fair optimum with all public boards in advance. Average exactly
over all 16 possible sequences of fair answer bits. Require at least
100 eligible streams in each group, a mean shortfall at most 0.01
per eligible trial and positive lower 95% paired interval endpoints
against both equal and uniform on that exact expectation. Require
both groups for transfer. Report all exceptions and their causes.

Separately compare observed repairs on the scrambled arm against
equal, forecast, split and uniform. Require positive lower interval
endpoints against all four in both groups for a claim of improved
scrambled steering. Compare switch with cover and forecast on every
arm. Describe any loss from the choice of strategy. Report these
even if the fair comparison passes. The two studies are separate.

## Next step

carrier: catalytic_tape
geometry: how an action partitions attainable answer strings
tape-native loop: borrow, compare, restore, spread feasible histories across answers
repro: python3 -B run_steering.py check
hardware dependency: none
