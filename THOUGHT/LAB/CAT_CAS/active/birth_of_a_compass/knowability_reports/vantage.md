# A wrong prediction can supply a new viewpoint

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_vantage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating new viewpoints from violated predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim

Research-Gate: diagnostic finite theorem, failed live succession and cost loss

[Goal](GROWTH_TEST.md) · [Original cube](THE_GEOMETRY_OF_KNOWABILITY.md) ·
[Plan](VANTAGE_TEST.md) 6bcfb6085 · [Learner](vantage.py) and
[grader](audit_vantage.py) cc46ff10b · [Ledger](vantage_stream.jsonl) ·
[Final state](vantage.holo) · [Checks on paid evidence](vantage_limits.py)

One wrong prediction gave the Compass a place to retest its whole
model. On the first 48-button panel, **33 earlier button assignments
failed from that viewpoint**. One was the localized cause. The other
32 were exposed by follow-up readings. On the next panel it found
22 such errors including the one it localized.

The live stream did not meet the two-successive-revision criterion
within any fresh panel. Zero adjacent pairs qualified for knockout,
so the registered external causal depth is unestablished. A cold
restart made two successive revisions on the second panel. Carrying
old viewpoints cost more for the same coverage. Stop this retention
policy. The dimension argument below survives the cost loss.

## What the Compass did

At home the first panel returned zero. So did every individual
button. The initial model assigned every button the identity action.
On reading 50 a combination produced a different response. The
controller replaced buttons by their predicted roles, keeping the half
of the path with different endpoint readings. It isolated button 0.
The new viewpoint happened to equal the original failed setting.
Remeasuring from there, the controller built 256 distinct predictive
states from a previously constant model.

On the next device the first viewpoint was inherited and remeasured.
It exposed 16 states. The controller then predicted incorrectly on
setting 46039498033521. This time it chose a different setting,
46039495081984, isolating button 22. Adding this perspective and
remeasuring expanded the model from 16 states to 256. A separate
audit recovered the old assignments using only recorded measurements
and counted the failed roles at the new viewpoint. Those roles were
indistinguishable from their previous representatives across the entire
old measurement table.

I supplied the commuting switches, the representation of an action
as a shift on a learned table, bisection, projection, sampling, memory
rule and shortest-path compiler. The learner chose the representatives,
views, expansions and resulting programs. It saw neither the physical
wiring nor the grade. The two carried contexts were learned on these
panels. No parser rule from [Mirror](mirror.md) was installed on a
circuit. I changed the interface and supplied this learning mechanism.

## The invariant

Write + for composing sets of toggles by symmetric difference.
B is the current span of representative buttons and C the stored
viewpoints, including home. For b in B, form the response vector

    F(b) = (f(c+b) for c in C).

Maintain that no nonzero shift preserves the whole table. This is
equivalent to saying that any two representatives can be separated
by some future test consisting of a translation in B and a view in C.
Their current readings may be equal. Initially B has one point.

For a new button u compare the entire adjacent table F(u+b) against
the translated tables F(d+b) for d in B. There can be at most one fit,
since two fits would give a nonzero invisible shift. If there is no
fit, double B by adjoining u. Any invisible shift on the doubled
table would either be invisible on the original half or equate the
adjacent half to a translate of it. Both are impossible. Adding a
viewpoint never removes an existing distinction.

Once all buttons have roles, extend the assignment by addition to P.
The proposed prediction at x is f(Px). If it is wrong, walk from x to
Px by steps u+P(u) for buttons pressed in x. The endpoints differ.
Bisection needs at most ceil(log2 h) intermediate readings for h
nontrivial steps. It finds y and y+u+P(u) with different readings.
Every old view translated by any b in B had equal responses across
this same step. Add y to C. On the old table the button's unique
fit was P(u). The new reading at b=P(u) rejects that fit. Consequently
the next completed refit must add at least one independent direction,
even if a different button forces the first expansion.

Each localized contradiction therefore at least doubles the number
of certified distinguishable states. With r observable binary dimensions
there can be at most r such revisions from a one-state start. The
bound is on revisions, not readings. Finding a contradiction can
still be exponentially expensive.

The distinction between a failed query and a useful viewpoint is real.
For three switches returning one at majority, zero and seven have
opposite readings. All three individual flips are silent at both
ends. Keeping seven alone leaves every identity role valid. Stepping
from one to three exposes a direction immediately.

[FormalGen](vantage_proof.py) verified [Lean lemmas](Vantage.lean)
for the doubled table and rejection of the unique prior fit without
axioms. It rejected a changed statement. The path argument, device
assumptions, finite census and implementation are separate checks.
Certificate `48636bda254107f3c5dd1e863f5998ae72d15fafb0d55ad289e570828577bdca`.

## Exact tests and the missed wall

The independent four-switch census grouped positions by their response
to **every** continuation. All 65,536 binary truth tables ended with
the exact minimum number of predictive states when given exhaustive
challenges. Of these, 578 required two context additions under this
procedure. This does not establish necessity against other learners.
On the separate retrospective ratio reading, flipping all four switches
preserves the unordered pair of complementary prime products. The
controller recovered eight states over sixteen settings.

The five new devices each had 48 physical buttons. The first four
controlled eight hidden toggles. Their responses were four adjacent
pair conjunctions, the count of those conjunctions, a threshold of
five and the four conjunctions with dense wiring. The final device
lit only when all twelve hidden toggles were active. There were no
test labels in training. Each row gives the number of distinct paid
settings. An asterisk marks a failed end-to-end check.

| Meter | Live | Cold | Whole failure | Random view | Home only | Live forward + undo |
|---|---:|---:|---:|---:|---:|---:|
| Four pairs | 21122 | 21122 | 21120 | 21121 | 50* | 594562 |
| Count | 31620 | 31620 | 21120 | 31619 | 50* | 1098440 |
| Threshold | 31616 | 21126 | 31620 | 21125 | 54* | 1078322 |
| Dense pairs | 31616 | 10624 | 10624 | 10624 | 10624 | 1078300 |
| Rare light | 275* | 177* | 177* | 177* | 177* | 10372 |

The whole and random controls start without carried viewpoints.
Live versus cold isolates carry. Cold versus whole or random compares
how a fresh reader builds views. Reversing scalar labels changed zero
paid traces. Every completed challenge streak on a fresh device used
128 previously unpurchased settings. The live arm used 116,249 readings
and 3,859,996 physical button presses including undo. Cold used 84,669
and 2,244,716. Whole used 84,661 and 2,464,094. Each physical query
restored the borrowed bytes and checked SHA-256. Reuse reduced the
number of visible surprises but increased the work of fitting roles.

After training, the grader explored the joint image of physical and
predicted states under all 48 actions. Each reachable pair has a
witness program and the set is closed under every button. This checks
all 2^48 combinations without listing them. Each first-four live
model reached 256 such pairs with zero errors. Breadth-first search
on the model produced minimum-toggle programs for every reachable
output, checked against physical breadth-first search. Executing one
per output and reversing would add 128, 40, 10 and 44 pulses respectively.

On the last device every arm missed the same rare output. Live
visited 275 settings and declared a one-state model. The grader found
one wrong joint state among 4,096 and a missing control. All twelve
singleton toggles are present, so every internal state has the same
number of external preimages. A uniform test misses this light with
probability 4095/4096. A streak of 128 misses has probability about
96.9 percent. For a family allowing either a constant or one arbitrarily
placed light, even one unqueried internal state prevents a certificate
of constancy. No amount of confidence in the current projection fixes
that logical gap. The carried final packet contains this failed model,
which must not be treated as verified.

## Replay

    python3 -B audit_vantage.py check
    python3 -B vantage_limits.py
    python3 -B vantage_proof.py

The initial census, all arms, verification and recording took 12.00 s
elapsed, 13.11 s user and 0.12 s system, peak 112,352 KiB. Byte replay
took 11.29 s. The largest serialized live measurement log on a single
device was 568,938 bytes, separate from program and interpreter costs.
Ledger SHA-256 `8be95b30b5d4c8eed0e23d35d86cd8918f7fe31e38518672e37895e8a955654e`.
The Go dispatcher could not obtain attributable managed Scratch. I
worked locally. The new question is how the learner can deliberately
seek a counterexample to its most successful model under a bounded
structural assumption, or abstain when no affordable certificate exists.
