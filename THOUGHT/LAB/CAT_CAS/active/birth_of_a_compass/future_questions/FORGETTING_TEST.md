# Can a question anticipate what the observer will forget?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds

## Prospective follow-up

The [exploratory replay](forgetting.json) found 1,028 pairs of first
sites with equal immediate survivor sets and different later survivor
counts. Holding all five old constraints fixed erased this difference.
Now test a repair in a fresh bank. This tests prospective control of
logical ambiguity. We do not assume that the real replacement follows
the observer's surviving rule family.

Pin the previous results and training material by SHA-256 before any new
measurements. Fix the code used for site selection before acquisition.

```text
93902fd8c4451a45a54345c77a7ebb5b567942e2cc664fad34ec296cfe430d08  results.json
05c660359a1c46569cd3dd3f8ddc1bcbcad728112d97d5d15f4f06523e5835b4  forgetting.json
4167c73b8b88dfbe635b9674d423528c6ea4ea0aa92f23d75cc8d5070a485279  train_paid.jsonl
203d57ed47aa572e88d49585c1bc51e14f67ab15d289cef0e2776259de89847d  fit.json
```

## Conditions

Measure IDs 2300 through 2395 by mapped_row, seed 4200000000 and
stride 10000. Keep the same controlled preparation, matching, reset
and exclusion rules as in [the first protocol](PROTOCOL.md). Test
T = 3, 7, 9 at d = 2, 3. With 96 eligible streams there would be
576 contexts. Require at least 72 eligible streams for positive claims.
Each first action belongs to a class defined by exactly which rivals
from the five recent purchases would agree with B on that action.
This classification uses only public data and the remembered rule.
Group sites before observing outcomes. Compare within each class with
at least two sites and at least one immediate surviving rival. Count
noninformative classes and contexts too.

Predict the fraction of those immediate rivals that can still match B
until the first possible activation. Follow the standard rolling split
for subsequent purchases. Use these first-site choices.

1. **Cyclic.** First eligible site scanning from public q.
2. **Frozen learner.** Minimize the previous fitted blind score within
   that class. Use the public features and supplied d exactly as before.
3. **Fewest.** Minimize the number of rules that the next split will
   consider on a B answer, after dropping the oldest observation.
4. **Simulated.** For each candidate first question, suppose it returns
   B's answer. Use 256 old pairs of public panels as possible futures
   (indices 18, 40, 62 and 84 paired with the next panel from each
   training stream). Simulate d − 1 more split purchases under B. Count
   the original rivals still matching all answers across these futures.
   Minimize that count. A control simulation keeps all five initial
   constraints, so every member of a class should tie.

Break all ties cyclically from q. Commit choices before scoring the
fresh future. Compare with the best site in each class in hindsight
and with uniform random choice averaged exactly. Verify by running
the actual rival paths, including paths after a miss. Buy one sign
per panel per trajectory. No real future panel, hidden identity,
stored-world label, schedule or rival feedback enters a proposal.

## Judgments

Average the remaining fractions equally over eligible classes in a
context, then equally over contexts in each stream. Give a context
without an eligible class the same zero contribution to every method.
Also report results conditioned on having a class. Bootstrap 20,000
whole streams, seed 4300000000. For each of Fewest and Simulated, claim
a controlled gain only if cost is lower than both Cyclic and Frozen
learner, with more stream wins than losses and strict gains on at least
two thresholds against each. Require the same against Fewest to credit
simulation with added value. Publish paired differences, descriptive
95% intervals, support, counts and both distances separately.

A more stringent comparison lets each policy pick among all 16 sites.
Fewest first minimizes the number of current matching rivals and then
the number in the next split. Simulated minimizes the absolute count of
surviving original rivals over the 256 imagined futures. Compare with
challenge, ordinary split, the frozen learner and hindsight. Score
against the full initial rival set, zero for empty sets. Require the
same criteria versus challenge and the frozen learner for a claim
of unrestricted improvement. Results inside tied classes alone are
insufficient. Check the two-rule case and the role of forgetting in
Lean. Keep calibration and the supplied simulator explicit.

## Next step

carrier: catalytic_tape
geometry: choice among identical immediate partitions with different future refinements
tape-native loop: borrow, compare, restore, simulate from past panels, choose, buy and revise
repro: python3 -B run_future.py check
hardware dependency: none
