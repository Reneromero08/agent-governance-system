# Can a shared shape help without as many bad individual changes?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_validation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choose a safe change and Q34 test portable predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite clock laws and conditional decisions after a noisy alarm

Register after [the team comparison](teams.json) and before testing
any new events. In the 32-reader cohort, the shared policy put 545
individual forecasts below the healthy baseline. Of these, 417 occurred
in events with a correct packet. Use the geometry of the validation
test on each recipient's **whole posterior**. Try to preserve the gain
from sharing while avoiding those weak local alignments.

## New data, same equipment

Use the same paid devices and the 32-reader design in [the team
protocol](TEAMS.md). Retain their measured calibrations. Reserve the
next 256 independent events, e = 256 through 511, using the existing
per-event draw conventions. Use the same 288 and 65 trial generator
lengths for pairing. The equal allocation consumes 40 trials per
reader. With sharing, reader zero consumes 288 trials and each of the
remaining 31 consumes 32. Count the sender's own unrestricted forecast
and the same message costs. Use a stale packet from the next event,
wrapping within the fresh cohort, as a stress test.

## A fixed rule with an explicit assumption

For a live seven-bit packet, assume it names the correct class with
probability 3/4 and otherwise is drawn by choosing an unrelated uniform
word and reporting its class. This deliberately simplified reliability
model follows the earlier 206 correct packets in 256 events. It is
not the true learned sender channel. Its posterior weights on individual
words are proportional to local likelihood times

```text
1 + 3 * (2772 / class_size) * indicator(word belongs to packet).
```

Form the rounded posterior mean w. Find the largest fraction t among
1, 7/8, 6/8, 5/8, 4/8, 3/8, 2/8 and 1/8 for which the posterior mass
of words x satisfying

```text
2Q x' G w <= t w' G w
```

is at most 1/40. If none, use the center. A tie counts against
deployment. Evaluate the fractions exactly on the 1/(8Q) grid.
This is a model-based decision rule, with no distribution-free error
claim. It may fail under the real network of senders.

## Primary comparison and matched controls

Ask whether guarded sharing both increases mean gain relative to
equal allocation and decreases the observed number of harmful
individual forecasts below equal allocation on the 256 new events.
Report both results and paired differences by event. Keep all
failures. Compare with full trust in the sender, the 3/4 model with
no guard, the same model with a fixed half step and the guarded
and unguarded local posterior under equal allocation. For equal
allocation apply the guard to all readers using their own words with
no packet. Include stale full trust and stale guarded sharing. The
sender uses the same unrestricted forecast in all shared controls.
Report fractions chosen, observed harm, retentions, and correct or
incorrect packet counts. Freeze the forecasts before scoring. Do not
tune the guard on the new cohort.

## Next step

carrier: catalytic_tape
geometry: half-spaces of future gain within an eleven-dimensional cube
tape-native loop: borrow, XOR phase changes, read, reverse, verify, decide
repro: python3 -B run_validation.py check
hardware dependency: none
