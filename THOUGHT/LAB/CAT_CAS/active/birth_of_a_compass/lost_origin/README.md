# What survives when the clock loses its origin?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_origin.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 test the measurement model and Q34 transfer predictions after phase loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two observers of fixed-count synthetic clocks after a hidden reset

**A common starting point can disappear while a common pattern remains
predictive.** The Compass can tell which parts of a model are still
useful in this clock game, once it can keep the same word long enough
to compare patterns. We supplied three candidate explanations. The
learner did not discover a new law of nature.

Imagine marking eleven positions around a dial. Another reader starts
at an unknown place and might travel in reverse. If you see exactly
two neighboring marks, what should the other reader expect?

| Condition | Two neighboring marks | Two marks separated by one blank |
|---|---:|---:|
| R · same word after losing the origin | 30.737% | 0.297% |
| C · same word with blind marks scrambled | 6.385% | 6.385% |
| I · independent words | 2.029% | 2.029% |

These are [population probabilities](transfer.json) of two specific
outcomes among 126 possible shapes. Other outcomes account for the
remaining mass. Both examples have the same number of marks.
**Scrambling preserves useful information about count.** Treating
the two readers as independent would throw that information away.

## How we got here

The [previous Compass](../blind_landing/README.md) compared a named
reading with a second one after a hidden landing. Both came from one
word, a uniform set of eight high sites among 22. Here we allow a
failure partway through a stream. Either the blind lane loses its
origin on every word, or it reads an independent word.

The zero-delay self-comparison gives an alarm. The chance of two hits
goes from about 7.35% to 3.31% under **either** change. In eight
panels covering all 44 clocks, the alarm sounded after the change on
350 of 352 streams, with two premature alarms. Median detection delay
was 256 pairs including the triggering block. Three of 352 unchanged
streams produced a false alarm. Both failures share the same alarm
paths by construction. The 1% false alarm bound comes from a likelihood
argument, separately from these observed frequencies.

No adaptive choice among the old pairs can tell the failures apart.
Give the Compass a new ability to hold a word and blind offset fixed
within a trial. Two distinct sites per lane then suffice to change
the distribution. Three readings cannot do so. The [four-reading
example](METHOD.md) has total variation 0.000583, good for about
50.029% accuracy on a single trial at equal prior odds.

## Learning from whole laps

Read A in order and walk the blind lane by two ticks at a time. With
a uniform start the blind lane sees A half the time, otherwise B. The
two high counts on A and B sum to eight. The selected sensor uses 12
independent noisy readings per position and marks a site at three or
more hits. Ignore rotations and reflections. Each lap pair costs
264 raw readings. Twelve repeats was the largest value tried.

| Standalone diagnosis on the first panels | Right of 352 under R | Right of 352 under I | Mean bits across R and I |
|---|---:|---:|---:|
| Both shapes | 350 | 351 | 1,414.88 |
| Both counts, same sensor | 349 | 347 | 3,598.13 |
| Both shapes, one reading per position | 58 | 34 | 10,238.19 |

Count optimization chose the same sensor as shape optimization.
Using shape saved 60.7% of diagnostic readings against counts here.
The one-read version mostly abstained. A full alarm followed by shape
diagnosis succeeded on 348 of 352 reset streams and 349 of 352
independent streams. The [complete results](scores.json) include all
fees and abstentions. The diagnostic threshold bounds wrong calls at
1% under either specified law, with no promise of a decision.

But on the scrambled control the shape test called 327 cases
independent, 24 shared and one undecided. **Its two explanations had
no way to express partial agreement.**

## Keeping the part that works

We [registered a follow-up](PARTIAL.md) before drawing eight new
panels. One likelihood ratio checks count agreement. Another checks
the arrangement given the counts. The controller can now recognize
C, and passes a forecast to a new reader. These are fresh diagnostic
sessions without the alarm step.

| Truth | Declared R | Declared C | Declared I | Undecided | Mean bits |
|---|---:|---:|---:|---:|---:|
| R | 351 | 0 | 1 | 0 | 1,986 |
| C | 1 | 341 | 2 | 8 | 4,402.5 |
| I | 1 | 1 | 346 | 4 | 3,586.5 |

How well does a second observer predict a new blind shape after
seeing the corresponding named shape? Entries are average reductions
in multiclass Brier loss against the marginal forecast. Higher is
better. The new observation is integrated exactly for each stopped
decision. Report reading costs separately from prediction scores.

| Truth | Original two choices | Three choices | Keep all three probabilities |
|---|---:|---:|---:|
| R | +0.114076 | +0.114076 | +0.114121 |
| C | −0.005840 | +0.011870 | +0.012155 |
| I | −0.000325 | −0.000361 | −0.000304 |

The repair helps on C. It costs more observations under all three laws.
For example the two-choice rule used 2,509.5 bits on C, against 4,402.5
for the new rule. Under I the marginal is already correct, so any
change in prediction costs accuracy. The [new results](partial_scores.json)
retain that loss and the small number of mistaken decisions. These
are paired samples, with no claim that the small differences between
mixtures and single choices generalize.

## Where phase enters

Moving the start rotates the dial. Spacing between marks survives
rotation and reversal. A reading of that spacing changes the next
observer's forecast, even when neither observer knows absolute phase.
The [derivation](LAPS.md) separates four directions of dependence in
counts from 110 more in arrangement. Under R with the chosen sensor,
arrangement supplies 89.06% of the possible Brier improvement. The
amount is specific to the task. Both the fixed count and the possibility
of seeing the same component matter. No clock wiring is recovered
by this procedure. A new random origin at **each site** would be
a different intervention.

## Reproduce

* [Registration](PROTOCOL.md) at `2e4f7deb`. [First decisions](frozen.json)
  at `8915f31e`. [Follow-up](PARTIAL.md) at `9c325f55`.
  [Fresh decisions](partial_lock.json) at `0e38e054`.
* [Four-bit enumeration](minimum.json), [sensor design](design.json),
  [direct count and path checks](audit.json), [Lean](Origin.lean)
  and [FormalGen receipt](proofs.json). Lean checks finite cell
  arithmetic given the enumerated histogram, the common law for old
  decision trees, a comparison simulation, first-stop inequalities
  and the sign of the C forecast gain given the measured inputs.
  It does not certify the simulator, the rank derivation or model fit.

From this directory with NumPy 2.3.5 and Lean 4.35.0 on PATH.
The last command repeats the kernel check via FormalGen with a
writable managed disk Scratch directory in TMPDIR.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_origin.py check
python3 -B run_origin.py check --formalgen
```

## Next step

Can the observer use evidence against one proposed model to construct
a smaller predictive model, without being handed C? A first test is
to let the controller search for what still transfers among counts,
pair spacings and complete shapes, then score the chosen representation
on unseen kinds of corruption.

carrier: catalytic_tape
geometry: cyclic words and their classes under rotations and reflections
tape-native loop: borrow, shift by pi, extract paid readings, reverse and verify
repro: python3 -B run_origin.py check
hardware dependency: none
