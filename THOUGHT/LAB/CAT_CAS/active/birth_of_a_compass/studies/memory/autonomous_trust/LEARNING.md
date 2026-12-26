# An anonymous reader learns whether a line is useful

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_trust.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 price the evidence and Q34 learn the value of a message without answer labels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: privately named finite clocks with hidden message reliability

[The geometry](spectrum.json) gives an exact warning. Every one of
the 71 possible accuracy questions has ambiguous answers through
order five under arbitrary mixtures. We will estimate a **predictive
weight**, without assuming it equals the probability of correctness.

## Fixed test before collecting data

Use the 32 previously calibrated readers in their old order. Run 16
independent pairs of streams. A stream lasts 96 events. Position t in
side s of pair j uses event 4000 + 192j + 96s + t in the old
`freeze_teams.raw_data` generator. Use the original tape seeds. All
observers in an event share a class, with independent private frames.
The two sides have independent clocks. Exchange the two simultaneous
seven-bit broadcasts in the middle 32 events for even j and the outer
two blocks for odd j. This preserves even the empirical packet
frequencies. All 31 recipients on each side see its one incoming packet.
No learner sees a switch flag, position in a block, opposite stream,
other readers' evidence or sender confidence. Reset at stream start.
The pair is the unit for uncertainty estimates.

Charge 288 trials to the sender and 32 to each recipient, or 40 trials
each for the equal baseline, 1,280 trials of 132 bits per event either
way. The sender uses all 288 readings in its own forecast and sends the
class of largest total likelihood. Charge the seven-bit broadcast
separately. Read the union of paths once, truncating the old generator
at 40 for recipients. Use the last eight on those paths as a diagnostic
of message value and for equal allocation only. No learning on those
eight. Reuse all prior calibration receipts. No new supervised training.

## Rule

Start each local learner with uniform weights over a = 0, 1/20, ...,
1. Before each event take their mean r. Mix the uniform prior on words
with weight 1−r and the uniform prior on the announced class with
weight r. Condition once on the current 32 readings and issue the
posterior mean rounded to units of 1/4096. Use no other shrinkage.
With R the mean likelihood on the announced class divided by the mean
over all words, multiply each weight by (1−a)+aR, normalize, then
redistribute 1/32 of total mass uniformly. Only future events use the
updated weights. This is a two-component working model. Errors of an
estimated sender can be structured even with an intact line.

Compare that reader with the following fixed alternatives.

- Equal allocation with no communication, and concentrated allocation
  with the receivers ignoring the packet.
- Always trust, always mix at one half, and both old supervised steps
  on the half mixture from [policy.json](../forecast_validation/policy.json).
- Same online rule without redistribution, and with only the first
  two readings for updating the weights. All forecasts still see 32.
  With one reading for updating, the constant half arm is exact.

Primary comparison is online versus fixed half on mean gain across
all events. Also report paired differences against each control,
harmful changes versus the unchanged law, zero changes, mean prior
weight by time since a switch, and results by connection type. Report
count of correct packets, predictive log scores and the available
fraction of squared prediction gain using the old held-out settings.
Show standard errors across 16 pair means. Keep the same decision rule
regardless of the result. Check whether averaging a projected gain
estimate on the eight reserved readings recovers the direction of the
online versus half comparison. No per-event error certificates.

Seal all decisions, state trajectories and tape receipts by digest
before scoring against hidden labels. Replay and independently check
in the physical coordinates. A claim about optimal allocations,
universal trust or an unknown set of shapes would need another test.

## Next step

carrier: catalytic_tape
geometry: rotation classes of balanced patterns and the laws of repeated observations
tape-native loop: borrow, apply XOR phase changes, read, reverse, verify, update
repro: python3 -B run_trust.py check
hardware dependency: none
