# What survived three changes to the search procedure?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors

**The Compass repeatedly learned where to search. Relearning from the
same starting point produced the very same search procedures.** This
separates adaptation from the stronger claim that a previous change
helped it make a better next change.

The [exact coverage calculation](CAPACITY.md) shows why. The original
procedure already covers the maximum 99 of 384 possible rules per cue
pair. The change learned which 99 or fewer to prioritize.

Three independent training processes ran in succession. Each inherited
the preceding reader through a hash-checked `.holo` packet, diagnosed
unfinished searches, collected training evidence, selected a grouping,
changed 2,096 EIGEN_BUDDY parameters and verified all previous outputs
used for action. No intervention occurred between rounds. All three
updates were stored before any fresh installation was presented.

## What counts as a discovery

A simulated instrument has two four-bit frames. Take any reading on
either frame alone and every state occurs equally often, regardless
of orientation. Pair them correctly and one particular combination of
taps has a perfectly stable relative sign. The reader must learn **how
to assemble the right combination for a new cue**. It gets 20 purchases
on two calibration cues. A correct rule has to work twice more, using
previously unseen cues and fresh signs, after restarting from the packet.

For example, on installation 62032003 the previous procedure ran out
of purchases. The [third reader](found3.holo) made these observations.

| Cue | Probe | Sum across paired frames |
| ---: | ---: | ---: |
| 34 | 10 | 0 |
| 34 | 11 | +128 |
| 35 | 9 | −128 |

The surviving rule rotates the six-bit cue left once and XORs it with
14. Reopening that rule on cue 14 produced probe 18 and a positive sign.
On cue 22 it produced probe 34 and a negative sign. Both agreed with
the hidden deck. This case illustrates a correct deployment. Some
installations reuse a rule previously encountered in training.

## Prespecified results

| Round | Selected representation | Original | Preceding | Edited | Empirical table | Direct factors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Hamming weight | 35 | 35 | **111** | 106 | 111 |
| 2 | Remainder modulo seven | 38 | 35 | **111** | 109 | 111 |
| 3 | Bit length | 24 | 23 | **106** | 107 | 106 |

Each cell counts complete deployments on 128 independent installations.
Both follow-ups count together as one success. On 48 additional null
installations the edited readers abstained every time. They retained
the previous 216 historical answers. With the final weights, selecting
each earlier phase context reproduced its entire search on all 144
fresh and null inputs from that round.

Gains over the preceding procedure were 59.4, 59.4 and 64.8 percentage
points. Descriptive 95% paired bootstrap intervals were [49.2, 68.8],
[49.2, 68.8] and [55.5, 73.4] points. All three cleared the
[registered threshold](PROTOCOL.md). The small gaps to the empirical
table do not establish superiority. The direct factor estimator
reproduced **every** edited action. The native weights correctly stored
a policy that could also run without them.

| Reader | At 4 purchases | At 8 | At 12 | At 16 | At 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| First edit | 48 | 98 | 104 | 107 | 111 |
| Second edit | 32 | 82 | 104 | 108 | 111 |
| Third edit | 28 | 80 | 99 | 103 | 106 |

## Two checks prompted by the result

The [retrospective control](carryover.json) separated hidden rules
previously recovered during training or validation from unfamiliar
rules. It uses the union of all training arms through each round.
The edited readers succeeded on **300 of 314** installations with a
familiar rule and **28 of 70** with an unfamiliar rule. The latter
subset gave 12 successes to preceding procedures, 16 to the original
and 15 to the empirical table. These subsets were selected after
scoring. Repeated rules and one shared generator limit the conclusion.

Next, reset to the [pilot](../search_policy/candidate.holo) before
each round, keeping the same observations available for purchase.
The resets recovered exactly the same training examples and proposed
the same distribution over all 384 programs in every round. The
inherited reader spent 4,923 versus 4,952 training purchases in round
two and 4,458 versus 4,508 in round three. This small cost difference
includes the expense of testing the incumbent. It is insufficient to
establish a systematic improvement in the ability to learn.

## What changed and what was supplied

The [controller](blind_joint.py) grouped candidate translations by one
of five supplied features and used validation feedback to choose.
A [constrained update](plastic.py) learned log weights at new phase
addresses in the same native core while constraining the old responses.
The resulting [search](hunter.py) adds the mass of still viable
explanations for each probe, acquires a reading and revises its choices.
Failed probes remove explanations. No external answer key enters the
optimizer. The full representation menu, search algorithm, update
algorithm, legal paired observation and hypothesis language were
supplied. The three populations were deliberately biased toward
different members of that menu.

The access result holds against all unpaired observations in this
model. The reader identified a new joint probe for each solved
installation. The pairing primitive itself was supplied. No claim of
new access over every older Compass environment follows. The
[independent fourth family](../RECURSIVE_BOUNDARY_EXPANSION.md)
remains open. A stronger test must withhold entire rules, compare
against a reader allowed to relearn and test a change to how proposals
are generated beyond selecting a feature from a menu.

## Audit and reproduction

The [Lean source](Joint.lean) checked through FormalGen establishes
partner uniqueness on each side, a Boolean cancellation identity,
loan restoration and a conditional singleton release. The
[finite audit](census_joint.py) separately verified 8,192 signed
word and probe combinations, 64 flat cases and 256 marginal laws.
It reconstructed all charges, surviving families, loan hashes and
the two required follow-ups. The [scorer](judge_joint.py) checked
both program selection and the cold outputs. These checks do not
formally verify the Python optimizer.

The registered run spent 13,468 training purchases, 43,885 blind
purchases including controls and 2,832 follow-up purchases, totaling
8,563,840 paired shots. Proposal terms, packet sizes and per-arm
costs are in the [scores](scores.json) and [training ledger](train.json).
This is an observation budget comparison. The reset, replay, proof
and optimization costs are additional. No equal total compute claim.

Protocol `f6dabb21`, frozen code `2e1b65dd`, inherited packets
`021f74f5`, locked predictions `2a86dc07`. With Lab Python, PyTorch
and Lean 4.35.0 on PATH, run `python -B run.py check` here. Run
`python -B carryover.py check` separately for the retrospective control.

carrier: catalytic_tape
geometry: surviving rotation and translation rules for joint parity measurements
tape-native loop: borrow, pair, disturb, measure, uncompute and verify restoration
repro: python -B run.py check
hardware dependency: none
