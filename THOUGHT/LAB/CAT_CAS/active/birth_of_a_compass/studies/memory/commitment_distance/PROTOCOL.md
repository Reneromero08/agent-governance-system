# Can the Compass learn distance to commitment?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Before any fitting

At 5a18eea5 a [switch at four](../timing_inquiry/README.md) anticipated
activation at five matches. A fit at that one activation threshold selected
three. Now vary the number of prior consecutive matches T needed to let
the stored identity make a forecast. Tell the reader T. Withhold how
query timing should depend on it. Separate a learned relationship, useful
transfer, and a supplied one-step rule.

Pin the previous SHA-256 inputs below, with paths from the Compass folder.

```text
9c7f143f8466c3c7a2e1b225dfc1d6ba9db3054b5a944a3b27648ec9803d207a  timing_inquiry/results.json
60abae389bb7c23bb16d4674baeb252bbe5bc6ce4676e3e5e8f0625844e1ab32  timing_inquiry/records.jsonl
f40cdcb22979187ca4073f26456d27bf2c1e5c502ed7a52be695134727021d2e  timing_inquiry/observations.jsonl
4f19824b99de0d92ea69f334535a0786012926cf7ace0f200830f033738506df  timing_inquiry/training.json
28aaf28091879887f488bf81434661ad3554030fc6d606991f12818872afe065  timing_inquiry/timing.py
104d0feeecf1abba60f3cfe5af65296c49d18d21fee24ec9a7737a5f9b929860  timing_inquiry/sensors.py
f0266015d9707840bd15d82e6c3f14b2dc5d2dab0a3b6ba08e36e4fc0c83ebc4  challenge_memory/questions.py
89315cb6bdaf2c37c08069592e65a5f6667e697e487538154008574a0881f42e  challenge_memory/acquire.py
4151abac3fcfd2f9eacd27001789ce8a8ec6c76856351648fffeefd8f18a7e4b  rule_recall/slot.py
```

## Observer and budget

Keep the inherited live model, lookup table, standby rule, archive,
three public faces, fourth hidden face and 96 signed translations.
Before standby buy the uniform site q. Thereafter let r be the streak
of paid matches with the stored identity strictly before this panel.
The archive forecasts exactly when r >= T. A hit increments r and a
miss clears it. The live model keeps learning from every selected pair.

For a query cutoff k, challenge when r >= k and use a fallback otherwise.
Compare both random q and a balanced split of rules consistent with up
to five prior standby purchases. Keep that five-purchase window fixed
even as T varies. Challenge maximizes the number of those rules that
contradict the stored rule. Ties scan cyclically from q. Cutoffs 0..10
are literal, code 11 means never challenge. No clock, world ID, shift
time, target, scores or other policy's purchases enter the decision.

Each reader predicts all 16 signs and picks its one question before
receiving an answer. It pays for 48 public signs and one hidden sign,
each at 256 conditional restarts, on each of 96 panels. Use the same
measurement bank for counterfactual policies. At fixed fallback and k,
T only chooses the issued forecast from the already frozen live and
archive predictions. Neither that choice nor the score changes the
updates. Share identical paths and count aliases once as evidence.

## Train on 4, 5, 6, 8

Replay the archived timing_inquiry bank, IDs 1700..1763. Evaluate all
cutoffs, with both fallbacks, on all 80 scored panels in all four worlds,
including repeated prefixes. Use the previous uniform observer's logged
answer at q for scoring only. It is unavailable to the reader unless
purchased. Count squared forecast error twice on archive forecasts and
once elsewhere, exactly as in the previous weighted fit. Do not use
change labels in the loss. Report the ordinary loss optimum too.

Learn a line from the raw activation threshold to the query cutoff. For
integers a in -8..8 and b in 0..40 take

```text
k(T) = clip(floor((a*(T-5)+b+2)/4), 0, 10).
```

Include never as a constant candidate. Minimize total weighted loss
over the training thresholds and both fallbacks. Break ties by smaller
absolute slope, then larger intercept at five, then smaller signed
slope. Treat never as a zero slope with intercept 11. Also fit the
best constant on exactly the same data. Record the number and held-out
predictions of tied optima. No search on the test bank. Freeze training
results in Git before fresh generation.

## Held-out thresholds and histories

Evaluate T = 3, 7 and 9 on the same 64 fresh IDs 1900..1963 in order
using mapped_row and sensor seeds 3600000000 + 10000*i. Keep the
parent's schedule, stream randomness and four hidden continuations.
Warm up on A for 16 panels, observe B, then freshly scramble B within
A signs, then branch into return, changed shift, changed face or
continued scramble. The two intervening lengths are independently
22..28 as in timing_inquiry. Require correct decoding, byte restoration,
redacted replay and independent verification.

Compare the fitted line, fitted constant, fixed four, one before T,
wait until T, always challenge and never challenge. Include a mismatch
control for each moving prediction by supplying the planner 9, 3, 7
respectively while keeping the true activation thresholds 3, 7, 9.
Use both fallbacks and label cases where strategies coincide.

## Decisions fixed before fitting

1. **Learned distance.** Require the chosen cutoff to have the same
   strictly positive T-k(T) at all four training and three test thresholds.
   Report slope, intercept, and whether that gap is exactly one. Check
   every tied minimum before claiming the training data identify a gap.
2. **Useful transfer.** On the test bank score the actual forecasts on
   all 16 sites, before any purchase. Use the same archive weighting.
   Pool all post-fork panels across the four worlds, three thresholds
   and two fallbacks. Require lower loss for the learned line than for
   both the fitted constant and its own mismatched-threshold control.
   Against each require strict improvements at two or more thresholds
   and more paired stream wins than losses over the 64 IDs. Require
   criteria 1 and 2 for a claim of learned distance with useful transfer.
3. **Supplied timing.** Separately apply criterion 2 to one-before
   versus fixed four and mismatched one-before. This result cannot
   substitute for learning. Also compare one-before with waiting.

Report per-threshold and per-fallback ordinary and weighted forecast
errors, false archive uses on each stable replacement and shuffle,
genuine prompt returns (B stored, inactive at the fork, first use after
one through T fresh purchases), the number of challenges and opportunity
counts at r = T-1. Show when alternative cutoffs agree in action despite
different labels. Resample whole stream IDs together across conditions
20,000 times with default_rng(3700000000) for descriptive paired 95%
intervals on the main differences. No independent-site inference.
Check the timing and finite fit in Lean and connect results via FormalGen.
This calibration supplies the rule family, available actions and the
activation threshold. It tests generalization of the timing relationship.

## Next step

carrier: catalytic_tape
geometry: timing of a query relative to an activation boundary
tape-native loop: borrow, compare, restore, freeze predictions, buy one sign and revise
repro: python3 -B transfer.py --check
hardware dependency: none
