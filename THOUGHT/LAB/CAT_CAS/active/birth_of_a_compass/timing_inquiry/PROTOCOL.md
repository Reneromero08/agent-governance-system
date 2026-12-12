# When should the Compass test its memory?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B inquiry.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 when to test a stored rule and when to distinguish its rivals
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Registration

At e385ff17 [constant challenge](../challenge_memory/README.md) prevented
many mistaken uses of memory and delayed learning the replacement. Test
the proposed switch on fresh streams. Keep the family of 96 translations,
the parent tracker, five-answer compatibility window, one stored identity,
standby, five consecutive matches for reuse and one paid sign unchanged.
We supply the two query objectives and the observable state variable.
Separate a designed switch from fitting its timing.

Parent SHA-256 pins in order for results.json, records.jsonl,
observations.jsonl, acquire.py and questions.py follow.

```text
97767af5c54296dcd990bacdbd4873418da6027f3217da655ef13056d214400c
3eb28b9e0e9ee182c6685e235fd464a811caf99f0cb16b060745a08aeb66f1f7
3be9537ab32e6ee07e0ec83dc2ba9accd3588cb18901ce15a97709386bfc3a29
89315cb6bdaf2c37c08069592e65a5f6667e697e487538154008574a0881f42e
f0266015d9707840bd15d82e6c3f14b2dc5d2dab0a3b6ba08e36e4fc0c83ebc4
```

## Observable decisions

Use uniform q before standby. Afterward, r is the number of consecutive
matches already seen by the stored identity, reset to zero on a miss.
The stored rule issues the next forecast when r is at least five.
Keep the previous up to five standby purchases including misses. Split
asks for the sign that divides compatible rules as evenly as possible.
Challenge asks where most of them disagree with memory. Break ties on
the 16-site ring from q. Keep all streams and all mistakes.

- **Switch** is primary. Split at r below four, then challenge at four
  and above. A miss immediately returns the next query to split.
- **Split**, **challenge** and **uniform** keep a fixed objective.
- **Random fallback** challenges at four and above, using q otherwise.
- **Wait** uses split until r reaches five. This tests the cost of waiting
  until after memory has already taken over.
- **Coin** mixes split and challenge without using r after standby. Use
  the fraction of standby decisions with r at least four in the training
  switch trajectories. Compare this rational rate with a fresh independent
  uniform integer in the denominator range from NumPy default_rng with
  seed 3400000000 + 1000*s + i. This matches an old marginal rate only.
- **Fitted** uses the training winner below. Reuse a trajectory exactly
  when its policy equals another policy. Never count it as a replication.

## Fit before fresh acquisition

Run thresholds 0 through 5 and never (code 6) on the archived measurement
bank from challenge_memory, streams 1500..1563 only. Threshold t challenges
when min(r, 5) >= t and splits otherwise. Each replay sees one chosen answer
on its own path. No observer receives a change time, target, score, stream ID
or other observer's history. The simulator supplies the four old worlds.

Score each pre-purchase forecast on the **previously logged uniform answer**
at q. Count squared probability error once for the prediction and once
more if memory issued it. This explicitly prices a wrong confident reuse
twice. The fixed scoring sign is unavailable to the observer unless bought.
Sum all 80 forecast steps of all four branches including repeated prefixes.
Pick the least total loss, breaking ties toward the largest threshold.
Also report the unweighted optimum as a sensitivity check. The fitter
gets no boundary labels. Preserve the full table and freeze it in Git
before generating fresh histories. Make no choices from test outcomes.

## Held-out test

Use fresh streams 1700..1763 in order. Run mapped_row with sensor seeds
3300000000 + 10000*i and the shared offsets. Use the parent's schedule
and targets. After learning A for 16 panels, observe B, a gap with B
shuffled afresh within A signs, and an unannounced fork. Both lengths
are independent draws in 22..28 from default_rng(2900000000 + s).
At the fork B returns, its shift changes by XOR 1, it moves to the
third source face, or shuffling continues. The hidden worlds are
independent of the sites. Freeze all 16 forecasts and sites before
answers. Require paired emissions, correct decoding, byte restoration,
a redacted replay and independent reconstruction. Each path pays
49 signs at 256 conditional restarts for 96 panels.

## Decisions frozen before fitting

Apply all three criteria to switch. Evaluate fitted separately by the
same rules. A joint success requires every criterion. These finite paired
comparisons carry no assumption of independent sites or independent
branches. Report comparisons even when a criterion fails.

1. **Protect memory.** For each stable replacement, challenge must have
   fewer false uses than split. Retain at least half of that reduction,
   meaning twice the tested count is at most the sum of the two counts.
   Also reduce affected streams versus split, with more paired streams
   improving than worsening. Count every post-fork archive forecast.
2. **Learn replacements.** In each stable replacement lower pooled
   post-fork pre-purchase Brier error versus challenge. Require more
   paired stream wins than losses and more forecasts with at least
   80 percent live mass on the true replacement. Stay within 0.005
   absolute error above split in each. Report first times reaching 80
   percent, censoring, and scores excluding sites bought by anyone.
3. **Preserve returns and limit shuffle costs.** Within three streams
   of uniform or better for prompt correct recall (B stored, inactive
   at the fork, first use after one to five returning purchases). Allow
   at most 0.020 absolute increase versus uniform in first-ten return
   error, full shuffle error and the shuffle false-use fraction.

Assess timing by comparing switch to wait, coin and random fallback.
Report actual challenge counts, distinct proposals, uses before and
after five fresh observations and the shuffled gap. On common split
histories at exactly four prior matches, compare evaluator-only
contradictions at the proposed challenge and split sites. Count these
separately for each post-fork world. Give no extra answers to observers.
Check finite policy properties in Lean and link evidence with FormalGen.
No claim of discovering the query objectives or arbitrary environments.

## Next step

carrier: catalytic_tape
geometry: the two partitions induced by testing memory and separating plausible translations
tape-native loop: borrow, compare, restore, forecast, select one query and revise
repro: python3 -B inquiry.py --check
hardware dependency: none
