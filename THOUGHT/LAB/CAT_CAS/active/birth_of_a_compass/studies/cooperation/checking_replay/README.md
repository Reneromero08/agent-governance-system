# When does the Compass need a more reliable instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels

**A clean reading can be ambiguous even after a long run of correct
calibrations.** In the eight-path game the reader can tolerate arbitrary
changes between actions if each action holds still for its own checks.
On 4,480 fresh runs it made 4,446 correct decisions and deferred 34.
The previous shortcut made 196 errors. Changing the wiring **during**
the check caused 52 silent errors in the new reader too.

There is an exact limit in this game. If the wiring can change after
every purchase, no finite sequence of purchases of at most six commands
can prove that the upgrade helps. Allowing seven commands together
restores that possibility. A reader with this capability made 4,413
correct decisions, deferred 67 and made no errors on the same draws.

[Plan fixed before scoring](PROTOCOL.md) · [Results](results.json) ·
[Audit](audit.json) · [Lean checks](proofs.json)

## The same 64 attempts, two right answers

The [previous reader](../joint_sampling/README.md) tries to find out
whether a partner needs a third action. A panel gives each of A, B and C
a perfect score or a weaker score. A profile is the set of perfect actions.
Each population contains four distinct profiles. A panel draws one with
replacement, then draws a balanced realization of that profile. An upgrade
pays for itself exactly when each of A, B and C is the only perfect
action somewhere. Five of the 70 populations meet this condition.

Consider two populations. The first three panels in both cases show
A alone, B alone, then all three perfect. On panel four the earlier
reader buys commands 0 through 3 on each action.

| What is visible on panel four | World 1 | World 2 |
|---|---|---|
| Failed commands on A | 1 | 1 |
| Failed commands on B | 2 | 2 |
| Failed commands on C | None | None |
| Correct decision | Upgrade | Keep two |
| If we also buy commands 4 through 7 on C | None | 4 and 5 |

In world 1 the fourth profile has C alone. In world 2 no action on
that panel is perfect. Only C's wiring changes from the identity in
world 2, placing its two failures outside the packet. The earlier
reader buys 16 packets in total, receives **exactly the same outcomes**
and recommends the upgrade without a warning in both worlds.
The [witness](geometry.json) uses middle masks 53, 29, 60 and then
27 or 23. Extra copies of the shared history cannot rule out a
future change. A second purchase distinguishes this particular pair
if C holds still.

## Paying for a second look

The new reader retains every explanation compatible with the paid
responses on an action, even if another action has already been
calibrated. It can ask about B before deciding whether to finish A.
It stops checking a panel once every remaining explanation implies
the same transition. The possibilities are a repeated profile, a
particular new profile, or an immediate final decision. The reader
knows these rules and the family of possible worlds. It gets no
hidden chart, profile label or answer key.

[The search](policy_dp.py) uses the same 42 unresolved histories as
the previous study. An action's losing set is empty, an arbitrary
pair, or an affine plane of four paths. In the last case both other
actions are perfect. We checked all 70 balanced middle splits and
all 1,344 affine maps. The 70 possible four-command menus fall into
two classes represented by {0,1,2,3} and {0,1,2,4}. Within either
class the exact positions of first-packet failures add no evidence
beyond their count under independent uniform maps and origins.
A complement discloses the total. [Enumeration](command_space.py)
verifies these reductions.

For each unresolved state, the integer recurrence charges one packet
times the mass of the state, then minimizes the sum of child costs.
Every compatible population contributes equally because draws are
uniform with replacement and the transition identifies a new
profile or a repeat. The reader can ignore the identity of a repeat.
For the exact uncapped means, eliminate the self-loop with probability
(number of previously identified profiles)/4 at each transition.

| Policy | Exact uncapped mean packets | Capped mean packets | Right | Wrong | Deferred | Upgrades found out of 320 |
|---|---:|---:|---:|---:|---:|---:|
| Flexible checks | 20.3113 | 20.2813 | 4,446 | 0 | 34 | 311 |
| Finish each action immediately | 20.3917 | 20.3658 | 4,446 | 0 | 34 | 311 |
| Earlier sweep until first failure | 20.5983 | 20.5493 | 4,445 | 0 | 35 | 310 |
| Earlier local calibration | — | 15.4382 | 4,283 | 196 | 1 | 177 |

Here each action has an independent map and origin that stay fixed
through both purchases. All methods face the same 72-packet cap.
The score gives +1 for a correct decision, −9 for an error and zero
for deferral, less 1/640 per attempt. Intervals use 10,000 paired
resamples of the 64 blocks, each containing all 70 populations.
The primary test passed. Savings over the earlier sweep were modest
at 0.268 packets per run (paired 95% interval 0.230 to 0.307).
The net score gain was 0.00190 (0.00148 to 0.00251). Flexible checks
used fewer packets in 1,340 runs and more in 908, with 2,232 ties.
The planner minimizes expected packet cost under the supplied prior
within the specified transition and purchase rules. It may do extra
work compared with a reader allowed to discard partly understood panels.
We did not optimize the capped score.

| Wiring | Flexible errors | Flexible deferred | Earlier local errors | Earlier local deferred |
|---|---:|---:|---:|---:|
| Shared across actions | 0 | 34 | 0 | 21 |
| Shared for three panels, separate thereafter | 0 | 34 | 155 | 1 |
| Separate across actions | 0 | 34 | 196 | 1 |
| Fresh map and origin at each purchase | 52 | 2,090 | 238 | 1 |

When sharing holds, the local reader is faster and settles more
cases. On the switch it makes 94 errors with no warning. The two
worlds above show why checking for a warning cannot guarantee safety.

## When the map can change during a check

A weak ordinary action loses on a pair of the eight paths. Under a
fresh affine transformation all 28 pairs are possible. A packet of six
leaves one possible pair entirely unobserved. After a reset the pair can
move again. Any seven distinct commands intersect every pair and every
four-path losing set. This argument concerns **certainty**. Under a
specified random law, many short tests can still give statistical
evidence.

For purchases of at most six, every subset of up to two failures in
a packet can be reproduced by an ordinary weak action. Seeing failures
on all three actions forces the profile 000. Seeing three or more
failures in one packet forces an exceptional profile with the other
two actions perfect. Otherwise a singleton profile can fit the panel.
If no two forced profiles differ, all the evidence can fit a population
with the three singletons and one spare profile. Whenever an upgrade
population fits, a population without the upgrade also fits. Replace
A alone by 000, adding 111 as a fourth distinct profile if 000 was
already present. This preserves every possible paid observation in
the history. The likelihood can change.

The four-command cautious reader answers only when two distinct
profiles outside the singletons are forced. It gets 894 correct
negative decisions and defers 3,586 times. Its net score is −0.211.
Safety alone can be expensive.

| Moving wiring, 288 attempts available | Right | Wrong | Deferred | Upgrades found | Mean attempts |
|---|---:|---:|---:|---:|---:|
| Flexible checks relying on a stable complement | 2,338 | 52 | 2,090 | 66 | 51.03 |
| Earlier sweep until first failure | 4,331 | 130 | 19 | 225 | 75.68 |
| Cautious, four at a time | 894 | 0 | 3,586 | 0 | 262.95 |
| Seven at a time | 4,413 | 0 | 67 | 305 | 90.11 |

Many right answers lacked a guarantee. Of the flexible reader's 2,390
decisions under moving wiring, only 34 followed from the paid evidence
alone. The seven-command reader used the old action tree and received
stronger access to each panel. It could buy at most 41 packets.
All 4,413 of its decisions were forced by the evidence.

## The shape of a partial observation

In a separate exact analysis after the trial, [the enumerator](certificates.py)
gives the reader any purchase width up to a limit. Every purchase gets
a new hidden map and origin. Commands on an action may be used only
once per panel. We charge for every command.

Enumerating possible replies, intersecting their compatible action
types and projecting through the 70 physical panels recovers subcubes.
Write `1` for perfect, `0` for weak and `*` for unresolved, in A, B, C
order. For example, `11*` contains `110` and `111`. With seven available
all 27 faces of the three-dimensional cube are possible, counting
vertices, edges, squares and the whole cube. With a limit between
three and six only 11 are possible. With one or two there are eight.

The cube comes from three binary action properties. What the
instrument changes is **which parts of that cube can be established**
and what they cost. This cube is distinct from the four-port symmetry
group and the tetrahedron of confidence distributions in earlier work.

A population fits a history when it meets every observed face. A
population that benefits from the upgrade has the three singleton
vertices and one spare vertex. Every face that misses the singletons
has to contain that same spare vertex. If this fails, two faces already
disagree on a fixed bit. Conversely, if no such pair exists, the fixed
bits can be joined to construct a spare. [Lean](Faces.lean) proves
this for arbitrary binary coordinates with one spare.

### What stability is worth

[Exact search](certificates.json) found the cheapest favorable history
for each population. [A second search](stability.json) made all
purchases of up to six commands free, then minimized the number of
purchases of seven or eight. Both minima can be attained together.

| Populations | Decision | Least attempts | Least purchases of seven or more |
|---:|---|---:|---:|
| 53 | Keep two | 6 | 0 |
| 12 | Keep two | 17 | 2 |
| 5 | Upgrade | 27 | 3 |

* Six attempts can show a failure on each action on one panel, then
  three failures on one action in another. The forced vertices 000 and
  a two-perfect vertex cannot share the one spare slot.
* In the twelve harder cases, the population includes 111, two
  singletons and one of 000, 110, 101 or 011. Three attempts can
  establish that fourth profile. For example, after establishing 000,
  two seven-command checks on a different panel can establish `11*`.
  These faces share no vertex and both miss all three singletons.
* A favorable upgrade proof can show each singleton for nine attempts.
  Get one failure each on two actions and seven successes on the third.
  Repeat for the other two singletons.

These are **minimum costs of possible evidence**. A reader cannot
control which panel arrives or guarantee those outcomes. The observed
mean cost of a decision can be much higher. With a width limit of
three through six, the other 17 populations have no conclusive
histories at all. At width one or two, none of the 70 do.

For the search, a face rules out every population missing it. Keep
one true population feasible and choose any remaining opponent.
Every successful continuation must rule it out at some step.
Intersections commute, so the search can try each such step first.
The checks include closure of all per-action type intersections,
an independent two-face test for every negative case and a weighted
lower bound for positives. For each singleton, replace it by zero
(weight seven) or either adjacent two-perfect profile (weight one
each), padding with 111 if needed. The total rival weight excluded
by any one compatible face is at most its cost. All nine rivals
must be excluded, giving a bound of 27. The general accounting
argument is in Lean. The finite weights and the 70 optima were
checked in Python.

## Verification and scope

The [purchase log](purchases.jsonl) contains the answer, attempt cost,
warning count and hex trace per reader. Each group of four bytes gives
the panel number, action, command mask and failure mask. The order is
in [draws.json](draws.json). The borrowed 4,515,840 bytes were restored
with equal SHA-256 digests. [Independent reconstruction](evidence.py)
verified 1,659,638 purchases, 84 selected trees and 4,810 leaves,
reconstructing physical responses and possible populations.
[Replay.lean](Replay.lean) proves the pair threshold and the
possible-history criterion for the compressed evidence. FormalGen
audited and locked the sources, then Lean checked all 13 statements
directly. The simulation results and the connection from the physical
game to the signatures use finite enumeration.

Use Python 3.14.4, NumPy 2.3.5, Lean 4.35.0 on PATH and the Lab's
FormalGen package. From this directory run

```sh
python3 -B run_checks.py check
python3 -B run_checks.py audit
python3 -B run_checks.py replay
sha256sum -c SHA256SUMS
```

Check verifies the input graph, exact geometry, costs, trial summaries,
proofs and tests. Audit also reconstructs the paid evidence. Replay
regenerates every draw and purchase and compares the frozen bytes.

## Next step

Can a reader that starts with only short purchases decide **when to
ask for a longer stable interval**? Charge separately for holding the
wiring fixed. Compare with always buying seven and with a reader
that must complete every panel. Reserve fresh populations or a new
generator before treating a cost advantage as transferable.

carrier: catalytic_tape
geometry: attainable faces and the cost of ruling out every contrary decision
tape-native loop: borrow, measure, restore, keep compatible populations and choose the next purchase
repro: python3 -B run_checks.py check
hardware dependency: none
