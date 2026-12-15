# The reader learned something specific to the way it makes problems

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, paired modular readings, public triples and anonymous planner scores
VERIFICATION INPUTS: fresh fixed references, every physical fault, matched training, search costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run67.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate feasible failures and learn to search the same space better
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections

**Reader 67 generated its own solvable failures and learned a rule
that fits them. The rule lost on the main transfer test.** At a fixed
reference it kept 200 initial successes and recovered 46 more among
480 fresh games. Ordinary calibration recovered 51. Continuing the old
ranking with up to three new choices recovered 55 at lower inspection
cost. A wider retry recovered 56. Keep the exchange as a generator and
a way to test a solver. Do not promote its learned rule to the default.

## What the change of phase buys

A reference tells the reader how to interpret everything that follows.
For phase readings A, B and C, the original answers are B−A and C−A.
With B as reference they become A−B and C−B. Equivalently, rotating a
complex phasor by the conjugate of the reference subtracts that phase.
The four-symbol system works in quarter turns. The sign of the pulse
is also unknown. Both operations use signed differences.

We gave a separate interpreter eight candidate linear maps that undo
themselves. It saw 152 triples on alphabets of size three and five.
Only one map fit. Given the new first answer t and any later answer v,
the old pair is (−t, v−t). The next closest candidate made 118 errors.
All 623 triples on alphabets of size four, six and seven passed in
both directions. Changing a 212 contact into a 112 reference changed
the required mapping in 64 of 128 small signed examples. We only
exchange contacts that both use 112.

If a prediction for B−A disagrees with the actual first reply, either
B or A could be wrong. On exchanging them the two explanations trade
places. For a proposed later reply let x count simultaneous clean
matches and let s and u count matches with each contact taken as
reliable. The spent explanations number **s + u − 2x**. This prices
a second split using two margins and their intersection. An independent
audit explicitly constructed both explanations instead and checked
each shortlisted score on the historical and evaluation failures.

[FormalGen](proof67.py) locked [four statements](Branches.lean),
rejected four statement mutations and returned `lean_kernel_verified`
with certificate
`bb90f84b2ab593526443d8732be7f7decd30bfb07235ddad85e160061b1dd7f8`.
It covers congruence, translation, the two spent predictions and the
count identity. The simulator, selection and generalization claims
remain empirical.

## From verified solutions to lessons

[Reader 66](../learning_which_change_to_make/REPORT.md) left eleven
solvable failures across eight menus after changing the reference.
Five winning second questions fell beyond the first three choices.
Nine searches exhausted their budgets. When an audit used the old
anchor as a hint, all eleven solved within the original visit cap.
The learned retry recovered nine. Continuing forward also got nine
and the peak rule got ten. No hint or historical row entered training.

From 360 dense calibration games the initial planner solved 194.
It could exchange 129 opening pairs, preserving all 321,214
fault scenarios and their costs. The planner failed when restarted
at 26 of those new references. The experimenter removed each
source plan before attempting the new fixed game. A separate
ordinary stream supplied 168 failures. Use its first 26 in order
to match the number of lessons. Screening costs differed.

The [student](school67.py) received only per-rule success, visits
and inspection cost in a separate Python process. It chose the
rule with most wins, breaking ties by work and then index. Of 24
choices, two solved 25/26 generated examples. The cheaper by visits
ranked an opening by **how highly the other anchor would rank this
one**. It remained the choice in all 26 leave-one-out checks.
Ordinary training chose equal weights on all five features and won
15/26 on its own set. The training scores compare different tasks.

The engineering contribution was substantial. We specified the
exchange family, worlds, single-fault model, exact verifier, search
budget, 12-move shortlist, reciprocal feature, lookahead and available
weight combinations. The reader fit the map, generated the lessons
from its successes and failures, and chose which combination to
install. It selected a supplied single feature. We have no evidence
of independent invention of that feature.

The inherited EIGEN_BUDDY carrier and [.holo image](reader67.holo)
held the change from byte 124 to 25. Undoing the old word touched
248 weights, installing the new one touched 160 and the inverse
touched 160 then 248. Read counts were 40, 62 and 40. The prior
three words, 1,016 protected readouts and projection survived. The
original image returned byte for byte. The released interpreter and
codebook are required. The byte selects a rule and a map, it does
not contain the tree or the inherited planning program.

## The frozen test

The [protocol](protocol.md) and trained image were frozen at
`fb1a042af` before any fresh test. Each retry kept the anchor,
words, wiring, gain options, contact limit and visit ceiling.
Every accepted tree had to recover the word and sign and locate
and quantify every single fault, including a bad reference.

| Original games | Draws | Initial wins | Learned recoveries | Ordinary | Forward | Wider |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 180 | 105 | 27 | 31 | 35 | 35 |
| Two active bits | 96 | 26 | 17 | 17 | 17 | 17 |
| Sparse residuals | 180 | 45 | 2 | 3 | 3 | 4 |
| Four-port relabelings | 24 | 24 | 0 | 0 | 0 | 0 |
| Total | 480 | 200 | 46 | 51 | 55 | 56 |

The 200 wins and 46 repairs together covered 868,204 simulated
events at 6,579,088 contacts. Both numbers count all possible
fault scenarios. These are neither training exposures nor independent
statistical samples. The 24 four-port games exercised retention.
They had no failure on which to measure an improvement.

The learned policy beat ordinary training on ten individual failures
and lost on fifteen. Relative to the forward rule it gained nine
and lost eighteen. Removing reciprocal rank selected forward, while
removing lookahead left the learned policy unchanged. Restricting
choices to the base gain recovered 52. Shuffling ranks recovered 48.
Four random controls recovered 49, 41, 47 and 56. Of the 280 original
failures 97 exhausted their budget and 14 had no remaining candidate
under this retry rule. A bounded failure is not proof of impossibility.

| Retry on original games | Recoveries | Visits | Planner and ranking label inspections |
| --- | ---: | ---: | ---: |
| Reciprocal | 46 | 906,355 | 270,079,984 |
| Ordinary training | 51 | 983,971 | 325,682,072 |
| Forward | 55 | 939,647 | 230,858,376 |
| Wider | 56 | 1,425,541 | 891,492,864 |

The initial searches cost another 2,682,801 visits and 651,942,688
planner inspections for each strategy. The comparison charges
standalone histogram counts, including the full reverse pass for
the reciprocal feature. The joint evaluator computes all features
and caches duplicate action sequences. The wider arm keeps the
same visit ceiling and can propose more than three openings.
Actual total work varies substantially within that ceiling.

**Secondary panel.** The first 200 solutions allowed 165 exchanges.
The restarted parent solved 147. On the 18 resulting misses the
learned rule recovered 15, ordinary training 11, forward 13, base
gain alone 15 and combined forward and reverse ranks 16. The random
mean was 8.25. Thirteen of the 15 learned recoveries returned to
the original reference on exchange. Conditioning a test on how an
anchor was selected can make reciprocity especially useful. The
independent ordinary panel is the check against this selection effect.

## The reader reaches the same plan twice

The [walk audit](orbit.md) was registered after the main trial at
`ebd439c92`. Follow the deployed reader from the starting reference.
On every success, exchange the first pair if eligible and withhold the
converted plan. Restart the solver at that reference. Continue until
a stop or a repeat. Never disclose the incoming edge to the policy.

Of 480 starting games, 234 remained unsolved and 35 began with a gain
that cannot be exchanged. The **211** that took a step produced the
following outcomes.

| End of walk | Games |
| --- | ---: |
| Immediate return to the first anchor | 96 |
| Two-cycle after visiting other anchors | 91 |
| Incompatible gain later | 15 |
| Unsolved despite an independently checked policy | 9 |

The longest walk reached seven distinct references. There were
40 new failures of the parent on 39 menus beyond the start, each
with a verified solution. In all 187 cycles both directions reproduced
the transported tree after removing node storage order. There were
no longer cycles. In eight cycles the parent failed at both ends and
the retry repaired both. On dense game 13, for example, the reader
repaired anchor 11, moved to 38, repaired 38 and returned to 11 with
the very same plan. Counting the second success as a new strategy
would overstate what happened.

All 46 original repairs generated a verified exchange. **Fourteen**
immediately defeated the parent again. Seven came straight back,
three reached a different pair and four defeated the retry too.
The four concrete witnesses are dense games 78 and 88 and two-active-bit
games 17 and 29. The generated examples are genuine. A repeating
pair contributes no further independent problems.

### Why this happens

A further [exploratory audit](descent67.py) tested a sufficient
condition suggested by those 187 cycles. At either anchor, reversing
a base-gain pair negates the predicted differences, permuting the
four bins. Thus the root key based on squared demand, peak demand
and squared clean mass is symmetric. For ties use the sum of the two
question indices. At a fixed anchor this induces the same order as
the other question's index. The resulting finite lexicographic
order can be numbered by natural numbers.

Consider a step A → B → C. If C differs from A and the reader always
requires the score of BC to be strictly smaller than the score of AB,
it cannot keep moving to new pairs forever. Eventually it has to
return or stop. A deterministic reader without history makes the same
choice on return. [Two Lean theorems](Descent.lean) check the
conditional descent bound and repetition, with two mutations rejected.
FormalGen certificate
`80566f129f4447175f3fcbca62d6ea3eb7ae8ce66829b9bfb10f30f039408a3b`.

Of 548 exchanges there were 374 immediate reversals across the
closed pairs, 24 stops and **150 changes to a different edge**.
All 150 improved that same score, including 143 choices by the
initial planner and seven by the retry. No uphill step occurred.
The executable checked 1,620 edge scores from 311,500 signed counts.
This establishes the condition on the observed transitions. It
does not prove the bounded planner always obeys it.

## Costs and verification

| Stage | Planner calls | Visits | Planner label inspections | Verified events | Exchanged events |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training and controls | 1,546 | 11,147,357 | 2,219,759,224 | 2,177,856 | 321,214 |
| Eleven historical cases | 162 | 521,611 | 140,426,000 | 149,268 | 10,772 |
| Fresh panels and controls | 4,472 | 18,503,307 | 5,008,161,400 | 3,162,480 | 820,288 |
| Successive references | 1,147 | 6,952,917 | 1,707,348,632 | 2,339,332 | 2,229,782 |

In addition, training built forward, reverse and joint histograms
on 18,314,400 entries. Fresh evaluation used 94,338,080 such
entries and 314,588,736 explicit fault checks of candidate labels.
The historical audit used 3,003,200 and 10,090,752 respectively.
The standalone walk charged 30,196,016 ranking labels. See
[training](school67.holo), [historical](history67.holo),
[main results](results67.holo), [walk](orbit67.holo) and
[descent](descent67.holo) for separate counters, including the work
of controls. The rows overlap by design. Summing verified events
does not give a count of independent problems.

From this directory use the repository Python, C++20, Lean and a
managed disk-backed `AGS_LAB_SCRATCH`. The first command retrains,
checks image rollback, reloads it and replays the complete trial.

```sh
python -B run67.py check
python -B proof67.py
python -B read67.py
python -B orbit67.py check
python -B descent67.py check
```

Training and recording took 78.51 and 133.33 seconds here.
Independent cold replay of both took 126.58 seconds, 87.24 user
and 12.66 system, peak RSS 505,920 KiB. Replaying the walk took
91.68 seconds and peak RSS 529,216 KiB. Timings depend on machine
load. Replays reproduced all six packets byte for byte.

OpenCode Go DeepSeek Flash provided four exploration reports and
four implementation proposals. We retained odd-alphabet fitting,
anonymous success and cost, limited reverse scoring and the two fault
cases. The coordinator corrected the score priority and reference
used by the reverse comparison, chose exhaustive matched training,
integrated the mechanism and independently checked branch counts,
candidate order, the learner and physical replay. The Lab board's
Study 265 provided a reminder to compare with matched random choices.
Its scientific results are separate.

## The next question

Different policies recovered different games. The union of all tested
controls reached 98 of the 280 original failures. Four random orders
alone reached 86 and ten of the 98 were recovered only by random
orders. This is hindsight evidence for unused opportunities. It
cannot be credited to one retry.

**Can the reader learn when to leave a pair it already understands?**
Give it a memory of the previous transition and the cost of its own
failed branches. Let it test a different opening, without a supplied
escape rule. Keep the original verified plan in reserve. Reward
novel solvable problems and improved ordinary coverage at matched
work. Compare with a hard ban on returning, a random alternative,
the simple forward retry and the wider retry. Test on new menus
with no source plans. Require useful transfer before keeping a change.

carrier: catalytic_tape
geometry: exchange the first two readings using a learned change of reference
tape-native loop: reload the reader, change its instruction, run paired experiments, reverse the change and compare bytes
repro: python -B run67.py check
hardware dependency: none
