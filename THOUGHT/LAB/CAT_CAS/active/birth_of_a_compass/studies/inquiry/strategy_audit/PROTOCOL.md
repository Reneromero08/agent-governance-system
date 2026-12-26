# Can the Compass learn when to audit its preferred question?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B strategy.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Question and evidence boundary

Follow the [prior revision experiment](../prior_revision/README.md),
commit 11f08e31. Pin its journal at
`7d6b607530b5adbf790a27533ef5307eff1199e9a9e00bfcf1493219fb9a3d94`.
Give the selector no evaluation labels, counterfactual answers, stream
number, clock or change flag. A paid check is the only feedback.
We supply two possible actions, a confidence feature and a learning
objective. The experiment asks if the selector learns a useful
dependence between the state of its beliefs and the action.

## Same price, fresh draws

Use all 96 templates and previous native charts per stream. Use the
prior generator's plan and experiment functions at stream IDs 200..263
for training and 400..423 for testing. Drop the generator's proposed
random site. Use new tape seeds 1400000000 + 10000*i for training and
1500000000 + 10000*i for test setup i, with the prior disjoint offsets
indexed by local stream (0-based). Each visible face has eight ones.
Observe 48 sites and exactly one of the remaining 16. Each costs 256
conditional restarts. Preserve the 144 vote threshold. Log any missing
votes and skip their updates. Require complete, correct vote decoding
for the exact matched-world audit and report any exception.

Use the previous 96 signed-copy rules plus the independent model.
Start with weights 1 per rule and 32 for the fallback. Warm up on 16
A sensors with uniform purchases (site drawn with NumPy seed
1600000000 + 1000*id + i) without refresh. Then use the prior 1/32
refresh, 127/1/64 likelihoods and exact rational predictions on every
subsequent sensor. A targeted purchase asks the site closest to a tie
(smallest index first). An audit buys a uniformly random site, even
when it happens to coincide with the targeted site.

## Paired hidden worlds

On each training stream assign one condition by local index modulo
four in the order below. On each test stream compare all conditions
with common physical evidence and random numbers. Every hidden world
is determined before any private post-warmup action coins or sites are
drawn. The matched generator simulates only the original deterministic
buyer on stationary A, with the common warmup. It never sees the new
selector's choices or private draws.

1. Stationary A throughout.
2. Switch A to B and back to A at the two prior generator change times.
3. Independent balanced faces after the first change.
4. Matched. After the first change flip four of each sign on A, avoiding
   the original buyer's stationary choice. Use the generator's remaining
   randomness and reject coincidences with any of the 96 current rules.
5. Test only. As in matched, but swap just one of each sign. This is
   a weaker change outside the training conditions.

The reference site can move on a different history. Record first
exposure to a mismatch with A and distinguish deliberate audits from
targeted questions that now land on a different site.

## Learning without seeing the answer sheet

On each of the 80 training sensors after warmup make a fair independent
choice between targeted and audit. Use NumPy seed 1700000000 +
1000*id + i for a private 16-bit integer followed by a uniform site.
Lower draws select audit. Use the same convention on test streams.

If the NEXT purchase is an audit, use its one answer to score the
effect of the PREVIOUS purchase. Forecast the next public view from
the actual posterior and from the posterior retained had the previous
purchase and update been skipped. Both get the usual next refresh.
Reward the previous action by the reduction in squared probability
error on this one independent site. It is an unbiased sample of that
one-step improvement conditional on history and the next view. Do
not use any other site, the same purchase as validation, or a transition
across stream boundaries. Round rewards to nearest billionth for fitting.

Fit a decision stump on the largest signed rule's probability after
refresh, excluding the fallback from the maximum and including it in
the total. Consider thresholds of 25, 50, 75, 80 and 90 percent, with
equality on the higher side. Allow both action orders and both constant
strategies. Require 100 scored examples per action on each side of a
split. For each candidate use the mean observed reward of its chosen
action within each side, weighted by the frequency of the side in the
scored sample. Prefer constants on ties, then lower thresholds and
targeted before audit. Also fit the best constant. Record the fraction
of all logged decision states routed to audit by the chosen policy.
Freeze this fit and its evidence in Git before evaluating test streams.

## Comparisons and failure conditions

Use the learned rule, its action complement, the fitted constant, and a
context-free random buyer at the training routing frequency (nearest
1/65536). Include fixed audit probabilities of 0, 1/16, 1/8, 1/4, 1/2,
3/4 and 1. Each buyer has its own evolving state. Report the best fixed
rate on the test set as a retrospective benchmark. A constant or one
that makes no improvement is a valid result.

Primary score is squared probability error (Brier, lower is better)
on all 16 sites before the purchase, averaged across the original four
conditions with equal weight over their 80 test sensors. Use the stream
as the unit for paired wins. A useful learned dependence requires a
nonconstant fit, lower primary error than the fitted constant and the
rate control, and wins in at least 16/24 streams against each. Report
performance against every fixed rate. Do not tune on test outcomes.
Score the weaker shift separately.

Report first mismatch delays, abandonment of A (three consecutive
posteriors at or below 20%) and acquisition of B, A on return, or
fallback (three at or above 80%). Count through the last qualifying
sensor, starting with one. Censor at the segment boundary. Report
stationary effects, false abandonment, confident mistakes at 90%,
abstentions, forced accuracy (ties to one), post-purchase loss on the
other 15, and audit rates. Account for warmup and strategy training.
Independently check the fit, choices, truth construction and scores.
Verify finite identities with Lean and replay under FormalGen.

## Next step

carrier: catalytic_tape
geometry: sampled prediction error and blinded continuation rules
tape-native loop: borrow, compare, restore, choose one question, update and score
repro: python3 -B strategy.py --check
hardware dependency: none
