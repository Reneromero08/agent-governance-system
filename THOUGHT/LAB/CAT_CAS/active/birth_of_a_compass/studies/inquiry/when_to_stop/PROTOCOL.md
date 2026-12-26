# When should the Compass stop observing?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 stopping under noisy evidence and Q34 agreement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Internal registration before measurement

[Active inquiry](../active_inquiry/README.md) chose a useful experiment
but often got one wrong winner after two observations. Retain its two
tied explanations. Can a supplied sequential rule spend fewer episodes
on easy cases and withhold answers when the feedback is scrambled?

Use 512 new seeds 1410000 + 100*i, i = 0 through 511. Reuse the six
training starts, two unlabeled offers and six withheld test starts,
6,000 training episodes and four-step dynamics from the prior study.
Use the previous predictor to choose an offer. Freeze the two forecasts
and choice before outcomes. If the pair of aliases or opposing
predictions is absent, abstain at zero and count the case. No retuning
or dropping failures.

Take the anonymous target coordinate with the largest absolute gap
between the two estimated mean vectors of the first fitted forecast.
Break ties by local order. On the chosen opposite pair each forecast
predicts a sign at each endpoint. A vote supports whichever predicted
sign equals the noisy future sign. The rule sees only these votes,
without a map, physical identity, correct sign, true reliability or
controller. Test recovery on the full 16 states up to bit reversal.
Also report agreement with a separate control learner and forecast
loss on the six test starts. A withheld forecast predicts zero when
computing unconditional loss. Report conditional error separately.

## Fixed rule

Alternate endpoints using the balanced panel of 128 additional
episodes. After each individual observation let k be votes for the
first forecast out of n. Track two likelihood ratios relative to
fair votes, using design reliability 3/4 in opposite directions.

```text
A = 3^k / 2^n
B = 3^(n-k) / 2^n
```

- Answer with a forecast as soon as its ratio reaches 200.
- Abstain early when both ratios fall to 1/100 or less.
- Otherwise continue. Abstain at 128 if no decision was reached.
  Evaluate thresholds before the cap. Use integer comparisons.

For independent fair votes the two answer thresholds target at most
1% probability of ever answering by a two-sided bound. When the right
forecast wins each vote with conditional probability at least 3/4,
the corresponding reciprocal bounds early abstention at 1%. The cap
is separate. Test the assumptions, especially on corrupted feedback.

## Paired channels and comparators

Generate a single panel per world and reveal each version in order.
Keep the same choice, initial fits and test cases in every condition.

1. Clean labels.
2. Uniformly permute the 128 full target vectors once before revealing
   the first label. Preserve their histogram and never reshuffle when
   the budget changes. The resulting votes need not be independent.
3. Negate each whole target independently with probability .30.
4. Swap the two target vectors within every adjacent opposing pair.
   The relationship is now consistently misleading.

Compare at 2, 4, 8, 16, 24, 32, 64 and 128 observations. Use forced
majority with the first forecast breaking ties, and a fixed-time
two-sided binomial test at level .01 with abstention. Each fixed test
is run once at its stated budget. Also replay the prior practice of
stopping at the first unique empirical fit, checking after each complete
pair and abstaining at the cap if still tied. Keep every policy on the
same data stream. Report correct answers, wrong answers, early and cap
abstentions, spending and coverage. Count an error per world and also
per issued answer. Compare all rules, including unfavorable results.

## Predictions and verification

- Clean sequential recovery at least 98% of worlds, at most 1% wrong
  per world and average spending below 32. Expect fewer mistakes than
  stopping at the first unique fit. No cost advantage over every fixed
  budget is predicted.
- At most 2% answers on shuffled data, early abstention on at least
  85% of those worlds. Report the intermediate channel without a
  threshold. Expect at least 95% wrong on the inverted channel.
- Compute the complete stopping distribution by counting paths for
  independent votes. For a uniform shuffle of a balanced alternating
  panel, condition on its target sign count. Check all 129 histogram
  possibilities. Do not transfer an independent-vote bound by assumption.
- Check the stopping algebra in Lean and seal replay evidence with
  FormalGen. Numerical results and simulator assumptions remain distinct
  from the formal claims.

The prior fits and available offers are supplied. Budgets count new
observations only. A simulator generates counterfactual panels for
comparison. The policy has no access to unrevealed observations.
Reversible tape accounting covers the sensor acquisition.

## Next step

carrier: catalytic_tape
geometry: two parity forecasts and stopping along noisy vote paths
tape-native loop: borrow, disturb, read, uncompute, restore, verify and decide
repro: python3 -B run.py --check
hardware dependency: none
