# Reader 78 | When must a discovery change the next experiment?

FRAME: bridge
CONSTRUCTION INPUTS: public finite machines, pulse observations, unresolved button assignments and Reader 77
VERIFICATION INPUTS: all physical assignments and both target starts, paired controls
CARRIER: catalytic_tape
REPRO: python -B run78.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an inferred relation generate the next experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite state machines and a reversible software register

Research-Gate: diagnostic frozen comparison stopped on exact raw replay tie

[Protocol](protocol.md) at e96f64a0c. [Gate result](../../../../../_research/gates/compass-semiosis/001.result.json).
The registered one-trial budget is spent. Stop local tuning.
The 128 machine pairs are self-authored synthetic tests. Six button assignments
and two target starts per pair give 1,536 decisions. They are related cases,
so the counts describe the panel only.

## A concrete change of experiment

On table seed 79022, button 0 produced the calibration pulse. That leaves
two explanations for buttons 1 and 2. Reader 78 pressed 1 on the first
machine. A lit lamp led to pressing 1 twice on the second machine. A dark
lamp led to pressing 2 twice. In both branches a dark final lamp means
start 0. Among all 120 allowed commands, none distinguished the starts in
both branches, even if its decoder could depend on the first lamp.

A branch's meaning here is the set of future experiments it licenses.
For each branch take all words that distinguish both starts with a stable
decoder over the surviving assignments. Two nonempty sets with empty
intersection force any successful strategy to change its command. The
converse holds for two branches with separate decoders. A common word
can be committed before the lamp. This gives a test that ignores arbitrary
tie breaking.

## Exact paired results

| Correct decisions out of 768 per column | Paths | Random tables |
|---|---:|---:|
| Reopened interpretation | 744 | 720 |
| Direct raw replay | 744 | 720 |
| Erase first lamp | 36 | 636 |
| Best single B command per public pair, branch-aware decoding | 390 | 696 |
| Remove initial calibration, keep A command and reply | 300 | 378 |
| Reverse survivor order | 744 | 720 |
| Misbind the calibration pulse | 376 | 449 |

All other decisions were abstentions except the misbound control, which
made 368 and 271 wrong releases. The simulator answered its own chosen A
command truthfully under the actual map. Only the pulse binding changed.
All seven arms cover 768 decisions per bank. Reversal is a weak implementation
check since set construction already removes order. Both constant tests refused.

Each bank has 192 information situations (64 pairs times three pulse positions).
A separated the two maps in 186 per bank. Among situations with two successful
branches, commands changed in 177 path and 85 table situations. The independent
[audit](audit78.py) walked all 120 words simultaneously across four states per
situation. It confirmed necessity in 177 and **12**, respectively. Paths are
constructed to require specific sequences. Generalizing their rate would be a
mistake. Each forced pair costs a preset strategy two decisions. This explains
the entire 378-decision gap to the best preset. Erasing A also loses decoding
information, so the 792-decision loss measures a different intervention.

## Where the autonomy ends

I supplied the shared bijection hypothesis, finite-state simulator, two goals,
one read per stage, filtering, and length-ordered search through 120 words.
The [reader](reader78.py) computes compatible assignments and both commands.
It uses Reader 77's weights to judge separation at zero faults. Here that
reduces to testing two sets for disjointness. No new learning algorithm or
representation language emerged. The A policy is computed before generating B.
The harness evaluates both possible branches, selecting by the observed lamp.
The second planner receives only the restored assignments, public B and rule.
The same process reconstructs a fresh register. This is a logical interface,
not a sandbox or a live robot. Replay also ran in a new process.

The [raw solver](run78.py) independently computes the same shortest commands
and polarities from calibration and the first transcript. Equality is asserted
after computation. A discrepancy would invalidate the run. Full replay was
already sufficient for the same objective. This ceiling precludes any claim
of added predictive power from the register or an advantage over direct reasoning.
The preset comparator knows B and the possible branches before selecting one
word. It can abstain on unsupported branches. No-calibration can still learn
from the selected A command itself.

## Costs and verification

Per episode the common interface supplies one three-bit pulse and public
tables, up to two terminal bits and up to four presses per word. Per-episode
candidate search ranks sum to 22,192 and 32,376 for A and B on paths,
8,080 and 7,662 on tables. Actual terminal reads total 1,488 and 1,464.
Presses total 4,380 and 2,172. Shared simulations are reused in the harness.
Raw replay scans to the first A separator or exhaustion and evaluates all
120 B words per branch for the preset bound. It could stop at first success
for direct decisions. Gate costs are interface ceilings.

[meaning78.holo](meaning78.holo) holds the complete branch index and reversible
weight deltas. Nine distinct six-bit masks required nine EIGEN_BUDDY page writes,
596,808 raw page bytes processed and 2,292 encoded delta characters.
The 103,058-byte packet includes lineage and address overhead. The fresh register
read 13 pages with 636 weight queries including the parent rule. Both the
snapshot restoration and the carrier round trip were checked. Direct reasoning
needs no such register. The full recording including imports, parent checks,
controls and serialization took 48.67 s with peak RSS 508,064 KiB. Exact replay
took 51.44 s and 512,668 KiB. Separate audits and proof checks are extra.
No speed, compression or hardware claim.

Run in this directory with the AGS Linux Python environment and Lean 4.35.0.

    python -B run78.py check
    python -B audit78.py
    python -B certify78.py

[Episode traces](episodes.json) record both starts through each command and
its polarity. [Gate rows](pairs.json) record the decision. FormalGen verified
[retention, conditional decoding and forced choice](Consequence.lean).
Three changed statements were rejected. The first two proofs use propext,
the last uses no axioms. Certificate 96bec10e81080546e6bde432c7db16ea0250e51d77efcbb9a6fcdbba0ad33a91.
This excludes proof of the Python implementation or the empirical premises.

OpenCode Go deepseek-v4.1-flash supplied three explorations, three drafts and
three fresh reviews without helpers. I corrected a draft that separated maps
instead of starts and checked coverage, polarity and the order-control limitation.
A future test should withhold which relationship transfers and allow the
system to question that assumption when two machines disagree.
