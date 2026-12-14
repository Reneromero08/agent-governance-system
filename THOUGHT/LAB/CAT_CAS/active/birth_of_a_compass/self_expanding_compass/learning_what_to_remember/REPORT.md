# Learning which histories can share a decision

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback

**The twelfth reader recovered an optimal five-bit controller in the
four-port experiment from paid feedback.** After a cold restart it
used 32 messages and made every attainable choice across 28,237,824
cases. The exact benchmark, group coordinates, full payoff matrix,
previous lower bound and menu labels were outside fitting. Even
removing the 32-message cap produced exactly 32 messages.

This was the original four-port setting under a scramble of the action
names. It is a historical reconstruction. The [fresh experiments](PLAN.md)
were less forgiving. Only 10 of 36 new panels were perfect at half
the possible trials. A separate calculation showed that 22 could not
be perfect under the given memory caps. Two of eight ordered controls
led the reader to make false inferences.

## First change, the meaning of a memory

The [tenth reader](../learning_to_reconsider/DECODER.md) can tell if
equal signals would ever need different outputs. Using that test on
every action separates some histories that could share a ranking.
The learner generated small pairs of binary success records and tried
to find a ranking preserving every available two-action choice.

On pair two one history accepted both options and the other accepted
neither. A common ranking still worked. Its first revision admitted
too much. Pair three contained opposite strict preferences and
immediately disproved the revision. The next [program](memory.holo)
kept only actions where the two records disagreed. It fed the first
history's outcome on those actions and a constant signal to the old
veto. A shared ranking exists if the constant signal suffices. In
plain terms, the histories must never disagree in opposite directions.

Of 300 encodings, 16 agreed with all 336 development pairs. At widths
five to seven, it recognized all 56 shareable pairs among 144 fresh
ones. Literal matching recognized three. Next it selected among
96 procedures for allocating messages and ordering actions. The
winner processes histories with the most conflicts first, uses the
first compatible group, and orders actions by total successes in the
group. Validation on 24 panels reduced the total messages from 451
to 291 without a reversal. The [eleventh write](reader11.holo)
encoded both decisions and retained 1,325 earlier observations and
640 written values.

## Second change, the choice of what to measure

The learner reopened that model before replaying the new procedure
under a half-table sensing cap. It lost 1,362 attainable choices over
12 development worlds and still had 1,360 unknown outcomes. On
12 additional small fixtures it took all 36 readings per fixture.
It grouped pairs of trials solely by the equality pattern of their
four names. It recorded both possibilities whenever both occurred.
This learned three useful implications.

- Exchanging the two probes gives the same result.
- If one probe already determines the answer, pairing it with another
  preserves success.
- If two together fail, neither determines the answer alone.

The [search](trials.holo) selected a shuffled schedule among four
orders on these development tests. It propagates deductions, skips
predicted trials and disables the shortcut on a detected contradiction.
It validates four actions against one another in an initial pilot.
On 16 new validation worlds, lost choices fell from 1,795 to eight
and unread outcomes from 1,834 to 11. A mirror-only shortcut lost
277. The resulting [twelfth reader](reader12.holo) preserved 1,325
archived and 704 earlier written responses. Maximum drift was below
9e-16 in both cold tests. The locked parameters and earlier programs
survived. Both rollbacks recovered the parent weights byte for byte.

We supplied the two program languages, the pilot, the family of
perturbations, the new trial budget, the search and validation rules,
and the write machinery. These edits store executable instructions
in EIGEN_BUDDY weights. The test does not show invention of the
interpreter or unrestricted self-modification.

## Transfer after sealing at 0c0f96a5e

Each trial reports one bit indicating whether the two probes
determine the required decision across the calibration fixtures.
It does not report the hidden state or the correct final probe.
The sensor can evaluate a complete fixture population. That is
substantial supplied access. Unknown predictions are tagged separately
from measured and inferred observations. The ranker treats remaining
unknown entries as losses. The full codebook is shared, with only
the selected message counted against the communication cap.

The learner wrote [the codebooks](catalogue.holo) before a fresh
process generated follow-up menus and verified every implied outcome
against literal paired responses. A perfect panel requires zero
avoidable errors on all two-way choices, zero on fresh three-way
choices after restart and no incorrect extrapolated bits.

| Procedure at half budget | Perfect worlds of 36 | Missed pairs | Missed follow-ups | Paid trials |
| --- | ---: | ---: | ---: | ---: |
| Frequency only, no prior program | 0 | 49,934 | 1,095 | 14,592 |
| Literal histories | 0 | 45,747 | 1,013 | 14,592 |
| Eleventh reader | 0 | 47,656 | 1,064 | 14,592 |
| Mirror only | 0 | 9,814 | 202 | 14,592 |
| Twelfth reader | 10 | 6,866 | 133 | 14,060 |
| Hand-written implications, diagonals first | 0 | 8,689 | 194 | 13,615 |
| Twelfth sensing with literal grouping | 0 | 8,363 | 151 | 14,060 |
| Twelfth with relaxed storage | 30 | 82 | 4 | 14,060 |

There were 332,491 winnable pairs and 6,073 winnable follow-ups.
The paired improvement in perfect panels over reader eleven was
10/36 or 27.8 percentage points. The preregistered stratified
bootstrap interval was 7/36 to 13/36. The interval describes
variation among these generated worlds with a shared designer.
All ten gains were on rings. There were no perfect parity panels.

At one third of the trials, none were perfect. The fixed manual rule
missed 28,569 choices versus 30,719 for the learner. At two thirds,
the learner, mirror and manual policies tied at 14 perfect panels.
With ample storage the learner reached 36/36 at that budget.
[All controls](scores.holo) include every failure and cost curve.

The [post-score bounds](bounds.holo) use a covering by nested winning
sets and an equally large family of incompatible histories for each
world. All 18 linear worlds and four ring worlds exceeded their code
limits even with perfect information. Four affordable ring worlds
were missed. All four had six or eight unread entries. No claim
of zero regret follows from using a correct implication.

## The historical four-port check

The apparatus returned 71,389 bits. The learner inferred another
76,067 and left none missing. Its procedure produced 32 codes from
63 different success records. A [separate verifier](diagnosis.py)
built the raw opposite-vote collision matrices, checked the achieved
lower bound, and confirmed all 26,236,268 winnable choices and 2,985
winnable follow-ups. The [opposite 50/50 histories](../learning_to_reconsider/FUTURES.md)
received distinct messages 28 and 29 and prompted opposite choices.
The prior sampling procedure missed 1,315,426 choices. Removing the
memory edit with the same acquisition lost 50,016. A hand-written
diagonal-first rule with the learned packer tied the optimum using
69,399 paid trials. The learner reached the target but did not beat
that simpler sensing method. B3 also reached zero regret in seven
messages on 1,058 trials.

## A false extrapolation that survives a pilot

Six of eight ordered controls triggered the pilot. The other two
produced 77 and 90 incorrect deductions. All four hidden controls
had no winning plan. The code still issues a ranking and a record
of unresolved entries. It does not certify impossible worlds.

An additional [counterexample](alternatives.py) found two ordered
devices with identical transcripts on the 36 trials chosen by the
twelfth reader. At history 8, menu (0,3) demands opposite choices.
The construction uses 200 fixtures, two per ordered probe pair.
Only the specified failing pair erases its fixture's vote in both
positions. This realizes any binary payoff table when the first and
second positions may use different instruments. A predictor that
skips those observations cannot guarantee its conclusion without
additional structure. Both devices, [loan and transcript](alternatives.holo)
are reproducible. They are not claims about the 12-fixture generator.

## Verification and cost

[Lean](Implications.lean) checks the veto equivalence, aggregate
preference inequality and the three implications for deterministic
joint observations with the same instrument in both slots. FormalGen
locked the statements and rejected a changed hypothesis. The Python
verifier matches the cold rule to all 16 filter cases and the learned
30 conditional outcomes to those implications. The proofs do not
establish the assumption on an unknown sensor.

Reader eleven's development used 2,496 paired outcome bits, 4,172
ranking attempts, 4,050 synthetic packing bits and 217,085 validation
ranking attempts. Reader twelve used 1,365 pilot trials, 432 small
fixture readings and 4,968 acquisition comparisons. Validation used
5,316 more trials across three methods. Grading the development and
validation policies required another 24,647 ordered outcomes.
The neural writes used 1,408 and 1,536 Jacobian rows. At the primary
cap reader twelve made 87,082 propagation checks and 10,579 packing
comparisons. On B4 it made 363,504 propagation checks and 1,953
packing comparisons. The fixed manual implementation has no internal
propagation counter. These are specific measurements, not a combined
runtime or hardware speedup.

Run `python -B play.py check` with the repository Python and Lean
4.35. It prints per-process timing and peak child memory. Run
`python -B diagnosis.py check` and `python -B alternatives.py check`
for the two post-score audits. The previous score and the four
missed rings must stay out of later training.

carrier: catalytic_tape
geometry: the remaining ways to act on a shared memory message
tape-native loop: borrow dirty bytes, disturb with the pending distinctions and feedback traces, read, undo and verify SHA-256 restoration
repro: python -B play.py check
hardware dependency: none
