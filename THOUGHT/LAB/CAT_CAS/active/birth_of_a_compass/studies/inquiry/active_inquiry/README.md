# Can the Compass decide what to observe next?

**Yes, on this menu.** The predictor kept its tied explanations and
chose a new pair of starts where they predicted different futures.
It selected the useful pair in all 256 worlds. At the registered
budget of 32 noisy episodes it recovered the right distinction in
256/256 worlds. Uniform choice would average 75.2% on the same offers.

A simpler rule that never saw the outcomes made exactly the same
choices. It asked which pair added a new independent direction to
the sensor readings. Choosing well and knowing when to stop turned
out to be separate problems.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2

## Why a choice was necessary

[Prediction and control](../prediction_control/README.md) supplied an
informative pair after observing all eight even-parity starts. Every
unseen pair in that split would have worked. Here the evaluator hides
one even pair too. Both options are genuinely new.

Each world has four independently drifting signs. At four steps, one
sign retains more signal than all the others together. It determines
the population-optimal one-bit forecast and the best action when the
controller can reverse all signs. A reading succeeds if it splits
**all 16 states** the same way as this slow sign, up to a global bit
reversal. Only the evaluator sees the generating coordinates.

1. Train on 6,000 noisy episodes from six starts forming three
   opposite pairs. Use the same anonymous eight binary taps, repeated
   with different loans, and four permuted signed future targets as
   before. Keep all empirical minimum-error parity forecasts. The
   [implementation](inquiry.py) uses exact fractions to compare scores.
2. Preview two offers, each an opposite pair. Only one sensor byte
   per endpoint is visible. The offered pairing is supplied. The
   predictor receives no parity labels, state IDs, controller outputs
   or future observations for the candidates.
3. Score each offer by the largest squared distance between two fitted
   forecasts, summed across its endpoints and output coordinates.
   Choose the largest. Decline if every score is zero. Test the same
   rule on each offer alone. Freeze decisions before sampling outcomes.
4. Simulate each purchase separately. Refit using nested budgets,
   half at each endpoint. Use local coefficient order for any remaining
   tie. Test on the same six starts never used for previews or fitting.
   Measure mean squared error over all four future targets in expectation
   over drift. A forecast of zero has error 1.

The [protocol](PROTOCOL.md) is commit `2604335e`. All registered
thresholds passed. The 256 seeds vary coordinates, goals, sensors,
splits and noise within this one family. They share a fixed drift law.

## Choices and results

The predictor accepted the useful offer alone 256/256 times and
declined the other alone 256/256 times. The useful handle was first
123 times. Picking the pair farthest in minimum Hamming distance
chose it only 122 times. Both options can be equally far from prior
observations and have very different value.

| Added episodes | Compass recovered | Uniform expected | Unique but wrong | Ties | Compass loss | Uniform loss |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 129/256 | 129/256 | 0 | 256 | 1.1281 | 1.1281 |
| 2 | 224/256 | 176.5/256 | 29 | 9 | .9383 | 1.0332 |
| 4 | 243/256 | 186/256 | 12 | 1 | .8999 | 1.0140 |
| 8 | 251/256 | 190/256 | 5 | 0 | .8839 | 1.0060 |
| 16 | 256/256 | 192.5/256 | 0 | 0 | .8738 | 1.0010 |
| **32** | **256/256** | **192.5/256** | **0** | **0** | **.8738** | **1.0009** |
| 128 | 256/256 | 192.5/256 | 0 | 0 | .8740 | 1.0009 |

Uniform results are the exact mean over both potential purchases in
each world, hence fractional counts. Unique errors and ties refer to
the Compass. At 32, recovery improved over uniform in 127 worlds, tied
in 129 and worsened in zero. The mean improvement was **24.8 percentage
points** and mean loss fell by .1271. Sixteen was the first tested
budget with no observed mistakes. It is not a guaranteed sample size.

| Rule at 32 | Recovered | Mean loss | Still tied |
|---|---:|---:|---:|
| Forecast disagreement | 256 | .8738 | 0 |
| Added affine rank, no targets | 256 | .8738 | 0 |
| Farthest in stable sensor bits | 186 | 1.0140 | 134 |
| Other handle | 129 | 1.1280 | 256 |
| Useful offer, shuffled new targets | 134 | 1.1164 | 0 |

The controller independently trained on 6,000 episodes over the eight
even starts. Its frozen partition agreed with the predictor in 129
worlds before inquiry and 256 after 32 episodes. The journal field
`transfer` counts partition matches. No control policy trained the
predictor. The shuffled control preserves each batch of future vectors
while breaking their link to the chosen starts. **All 256 shuffled fits
had a unique winner. 122 were wrong.**

## One world to inspect

Seed **1312100** began with starts 0, 1, 3, 12, 14 and 15.
Two masks, 3 and 9 in the learner's local sensor code, fit equally well.

| Offer | Bytes visible to learner | Nearest distance | Forecast disagreement | Added rank |
|---|---|---:|---:|---:|
| A | 237, 230 | 1 | 0 | 0 |
| B | 233, 27 | 1 | 4.113 | 1 |

The predictor chose B. The evaluator knew A meant starts 13 and 2,
B meant 11 and 4. After two noisy observations of B, mask 3 was the
unique winner and its test loss was 1.387. After eight, mask 9 won
and test loss fell to .870. The learner would have declined another
observation after two. The registered budget sweep continued to
measure the consequences of that early stop.

## Why the two choice rules coincide

Use addition modulo two. The six training starts generate the entire
even half of the cube. For instance, an omitted even point x is the
sum of three retained points, obtained by adding 1100, 1010 and 0110
to x separately. Their offsets sum to zero. An odd point cannot be
such a sum. An invertible affine recoding preserves this relation.

The nonconstant parity readings on those six starts form seven pairs
after aligning polarity. Within a pair one reading is the other XOR
the parity of all four coordinates. Both assign the same forecasts
on the even half and swap the two output means on the odd half.
When those means differ, disagreement identifies exactly the starts
outside the training span. The [finite census](census.py) checks four
omitted pairs, four offered odd pairs, two menu orders and four endpoint
orders. All 896 comparisons (128 menus times seven aliases) marked the
useful pair, with zero false positives.

[Lean](Inquiry.lean) verifies the span, the disagreement criterion
under the alias and distinct-output assumptions, and the corresponding
choice. The supplied parity family and the structure of this menu are
important. The study gives no advantage over the label-free rank rule
and does not establish that the predictor could invent its own menu.

## After measurement, how certain could any learner be?

This [extra calculation](twins.py) was prompted by the unique errors.
It uses a separate equal-prior, two-world model. Given one latent map,
toggle the slowest and fastest signs together on every odd start.
This linear transformation is its own inverse, preserves parity and
keeps all even starts unchanged. It pairs the 1,344 admissible maps
into 672 pairs. The two maps require opposite slow-sign readings on
every odd start while yielding identical passive training laws on
even starts and identical binary previews.

Give a judge both candidate maps and the target encoding, but hide
which map generated the observations. On an odd start, relative to
the first map, the two distinguishing signs are retained with
probabilities `(1 + .92^4)/2` and `(1 + .20^4)/2`. Under the other map
both probabilities are complemented. Independent counts of matches
are sufficient. Half the sum of the smaller probability of each
count pair is the minimum possible average error for a forced choice.

| Noisy observations on the informative pair | Minimum average error |
|---:|---:|
| 0 | 50% |
| 2 | 14.16% |
| 8 | .9855% |
| 16 | .0410% |
| 32 | .0000941% |

These are [exact-law calculations](twins.json) rounded for display,
separate from the observed seed frequencies. Every finite outcome
sequence has positive probability in both worlds. No forced answer
can be certain after finitely many such observations. Lean checks the
twin identities and the logical consequence of shared support. Python
checks the maps and computes the overlap using rational arithmetic.

## Evidence and replay

[Results](results.json) give counts, source hashes, the schema and
sensor receipts. [Records](records.jsonl) contain each decision and
both purchases. Index purchases by menu position, then budget in the
order shown above starting at 2, then clean or shuffled. The old
sensor contributed 16,384 phase trials. The two-channel sensor cached
65,536 rows. Both audits check disturbance and byte restoration with
SHA-256. Stochastic episodes run separately in software.

[FormalGen](verify.py) links the [span](evidence_span.json) and
[selection](evidence_separates.json) receipts. The sampling results
are replayed numerically. [Tests](test_inquiry.py) include direct
refits using the earlier forecaster, changes to hidden coordinates,
a full transition matrix check and independent enumeration of short
observation histories.

Run here with Python 3, NumPy (tested with 2.3.5), the Lab FormalGen
package and Lean 4.35.0 on PATH. Use managed disk scratch.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B -m unittest -v test_inquiry
python3 -B run.py --check
python3 -B twins.py
lean Inquiry.lean
python3 -B verify.py
python3 -B ../../../../FORMALGEN/cli.py audit . --strict
```

## Next step

Can a learner decide how many times to repeat the informative
experiment? Test a stopping rule against fixed budgets on fresh
worlds. Measure wrong answers, abstentions and observations spent.
Include cases where the response channel is shuffled.

carrier: catalytic_tape
geometry: disagreement among tied forecasts on new starts
tape-native loop: borrow, disturb, read, uncompute, restore, verify and choose
repro: python3 -B verify.py
hardware dependency: none
