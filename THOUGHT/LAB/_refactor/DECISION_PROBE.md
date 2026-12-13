# Which question separates buy from wait?

**The useful change was how often the Compass could answer.** With a choice
of two questions and one noisy reply per round, it answered 378 times by
targeting disagreements about the move, compared with 343 by targeting
uncertainty about the map. The strategies spent 70,587 and 71,930 replies
respectively. The cost difference was 1.87%.

This is an exploratory comparison on 173 previously studied cases, repeated
under three noise schedules. The 519 runs per strategy share cases. No new
frontier protocol or model was trained.

## From overlap to a question

The [MERA overlap check](FRONTIER_CONNECTIONS.md) compares what two
instruments distinguish. Apply the same idea to the four possible neighbors
of a symbol in two candidate dictionaries. If the dictionaries share all
four neighbors, even different global maps make identical predictions for
this question at the same phase. When they disagree, each neighbor in
their intersection contributes one to a pairwise overlap.

For a proposed first symbol, let b(v) and w(v) count surviving buy and wait
maps that call partner v a neighbor. The sum of b(v) × w(v) over the eleven
partners is the total overlap across pairs that disagree on the move.
Compute it with intersections of bit sets. There is no need to enumerate
all pairs among 151,200 maps. The all-pairs version sums (b(v) + w(v))².
This recovers the two scores from [noisy calibration](../CAT_CAS/active/birth_of_a_compass/noisy_calibration/README.md).
The new test asks how they behave with the
[phase confidence reader](../CAT_CAS/active/birth_of_a_compass/phase_confidence/README.md).

The channel has two partner weights in each clock position. At a fixed
position the predicted probability of a partner is a constant plus a
multiple of its neighbor indicator. In a dot product between two reply
distributions, the linear terms are constant because each map has four
neighbors. The remaining term is proportional to the overlap, with a
nonnegative squared coefficient. This motivates the score. It does not
establish optimality when the phase is unknown.

## The actual comparison

Of the 240 packets following the original ten diagnostics, 67 already
have a unanimous move. Exclude those from all comparisons. Supply only
the public menu, offer and forecast data. On each round offer two distinct
random first symbols. First takes the first. Geometry minimizes all-pairs
overlap. Action minimizes opposite-move overlap, breaking ties by geometry.
Any remaining tie takes the first symbol. Select before seeing the tag,
predict after the tag, then pay for one partner. All three strategies use
the same options, phase positions, origin and random ticket at a given
round. The ticket maps to a partner for the chosen question.

Use the stationary eleven-position clock, the original prediction updates
every 32 replies and the original conditional evidence threshold. Stop at
the first unanimous move on a nonempty surviving family, an empty family,
or 192 replies. Count paid replies including abstentions. The policy can
choose its first symbol here. This changes the experiment's access model.

| Strategy | Correct | Wrong | Abstained | Correct before unique map | Paid replies |
| --- | ---: | ---: | ---: | ---: | ---: |
| First | 309 | 0 | 210 | 268 | 76,119 |
| Geometry | 343 | 0 | 176 | 289 | 71,930 |
| Action | 378 | 0 | 141 | 348 | 70,587 |

| Seed base | Geometry correct | Action correct | Replies saved by Action |
| --- | ---: | ---: | ---: |
| 804291 | 116 | 121 | 201 |
| 805291 | 108 | 127 | 844 |
| 806291 | 119 | 130 | 298 |

The last two schedules were added after the first result. Action spent
fewer replies on 218 runs, more on 127 and the same on 174. Of 321 runs
where both strategies answered correctly, Action saved 368 replies total.
It answered 57 times when Geometry abstained and abstained 22 times when
Geometry answered. Zero observed errors provides no new error guarantee.

## Why the earlier estimate was larger

In the idealized check, the observer can ask about any unused symbol and
receives **all four neighbors exactly**. Minimize collisions of the complete
neighborhood patterns. Fixed order needed 554 questions, Geometry 430 and
Action 339. Every answer agreed with the policy. Action stopped while more
than one map remained in 154 cases. The 21.2% saving belongs to this richer
observation model. Both the available choices and the reply changed.

## Replay and next test

From the Lab directory run `python3 -B _refactor/decision_probe.py --check`
with NumPy. The [script](decision_probe.py) validates two frozen manifests
and compares scores and transcript hashes with the [receipt](decision_probe.json).
The [controls](test_decision_probe.py) check literal pair counts, information
order and every reachable local score against direct group sums. Across all
12 first symbols there are 9,231,288 predicted-pattern, tested-pattern,
partner and mode combinations, yielding 25 distinct rounded increments.

For a stronger follow-up, freeze fresh packets and compare the same costs
under phase shifts and erased tags. Reject the proposed advantage if it
depends on known packets, increases wrong releases or vanishes on new cases.
Keep the running experiment's observation schedule unchanged.
