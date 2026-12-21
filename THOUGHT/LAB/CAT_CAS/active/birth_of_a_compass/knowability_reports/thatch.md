# Thatch | The rule that writes the next sensor

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic exact finite synthesis, transfer theorem and counterexamples

[Protocol](THATCH_TEST.md) 3be23f834 · [Locked run](audit_thatch.py) 3a278a5d8 ·
[Evidence](thatch_stream.json) · [Memory](thatch.holo) · [Goal](GROWTH_TEST.md)

**Three counterexamples led to a portable measurement rule.** It attained
the minimum worst-case bit count on all 295 full-receipt fleets and ten
ticket systems. A direct rank calculation tied it. Removing any one
discovery led back to the same program. The strict chain is **zero**.

## What the Compass did

In [Hedge](hedge.md) the learner chose where to deploy. Here an outsider
can choose any nonempty subset **after** a binary message about the hidden
baseline is fixed. Each incumbent bill is 2 or 4. The alternative adds a
common +1 or −1. The decoder gets the message, deployment mask and bills.
Find which strategy costs less in every possible world.

Apply [Grain's conflict criterion](grain.md). Draw an arrow x → y when
the same deployment and bills are possible at baseline x with +1 and
baseline y with −1. Separate every such pair by its message. This is
necessary and sufficient because every remaining receipt class agrees
on the answer. The supplied simulator builds these arrows by matching
bills. The [checker](thatch_check.py) also derives them independently.

The [learner](thatch.py) sees anonymous graphs. We supplied the conflict
construction, all 407 distinct closures of forward graphs through five
vertices, exact bit budgets via exhaustive partitions, a register language,
version elimination, tie order and validation. The learner proposed a
program, found the first graph where two decisions still collided,
removed all programs failing there, and reloaded the survivors via .holo.

| Selected challenge | Programs remaining | What changed |
|---|---:|---|
| Two ordered states | 2,752 of 24,576 | A one-step predicate separated them |
| Three ordered states | 720 | The previous bit began controlling edge retention |
| Four ordered states | 60 | A repeated computation replaced one-step sensing |

All 60 passed every school graph, with two groups of 30 by induced
partitions. The three updates occurred in one run. We supplied no ranks
or bit tables. Transfer used the frozen first fit. It did no further
learning during deployment.

## Why the rule works

For complete public bills, a collision requires identical incumbent
statuses off the mask and all new bills equal to 3. Thus x is strictly
contained in y as a set of high sites, and the mask equals their
difference. Conversely every strict inclusion collides. A chain of
H+1 nested sets needs H+1 distinct messages, even for an adaptive binary
instrument. In a finite strict order, giving each vertex its longest
outgoing path length h uses exactly that many classes, with H = max h.

The selected tuple (0,1,8,1,5) starts each bit with all vertices in X
and an empty lamp set A. It keeps in X only vertices with a successor
still in X, then sets A to the complement of the union of old A and
new X. On reaching empty X it emits A and keeps only arrows whose
destination emitted zero. It repeats on that changed graph. Validation
always checks the original conflicts.

After t inner passes X contains exactly vertices of height at least t.
A vertex toggles once per pass after leaving X. At pass H+1 the emitted
bit is therefore (H+1−h) mod 2. Write d = H−h. Filtering keeps targets
with odd d. The next maximum is ceil(H/2), and the new distance from the
top is ceil(d/2). Every vertex has access to each lower height by taking
a longest path and using transitivity. Counting retained lower heights
proves the update and preserves that access property.

Consequently the emitted bits, low first, are the binary digits of
**(d−1) modulo 2ᵇ** for b = ceil(log₂(H+1)). Zero distance gets all ones.
An initial hand derivation reversed the retained polarity. Lean exposed
the mistake. The corrected result matches the unchanged program.

[Six Lean lemmas](Thatch.lean) cover peeling, exact stopping, toggling,
preservation of lower levels, the binary identity and separation. The
proof needs direct access to every lower level, a weaker condition than
transitivity. The [post-run replay](thatch_identity.py) checked that
condition on 587 of 1,099 graphs, including 180 nontransitive ones.
The translation from receipts, lower bound and Python implementation
remain outside the kernel proof.

## Where it fails

Hide the bills on untreated sites. An arrow now exists exactly when y
has a high site outside x. Any such singleton deployment suffices.
Every distinct pair conflicts in at least one direction. Direct indexing
is optimal. Incomparable states point both ways. They remain in X, keep
both lamps off and preserve both arrows forever. Hence this program
works exactly on chains in this variant. Two incomparable singleton
sets suffice to defeat it. The full trace replay confirmed a two-way
edge in all 244 failed installations and the rank formula in all 356
successful ones, including tickets.

On all 1,099 forward graphs through five vertices without closure, the
learner met the exact coloring budget on 924, the direct longest-path
method on 806. A first learner failure has edges 0→1, 0→3, 1→2.
One bit suffices by separating {0,2} from {1,3}. The learned lamp
groups 0 and 3. These cases are a finite census, with overlap with
the school. There was no refit.

## Causal checks and cost

No program in this language fit the school with one inner step, a fixed
graph, or undirected neighbors alone. Yet every individual challenge
could be replaced. Duplicating its terminal vertex produces another
school graph with identical pass/fail outcomes for all 24,576 programs.
All 147,456 paired program executions verified this. The three independent
omission runs recovered the original tuple. Even program (0,1,8,1,9)
gives the same school partitions. Deleting each bit separately from
a successful deployment left an actual conflicting pair. Necessary
message bits and necessary learning events are distinct measures.

| Public channel | Certified jobs | Certified worlds / total | Sum of widths attempted | Direct | Index |
|---|---:|---:|---:|---:|---:|
| All bills | 295/295 | 718,114 / 718,114 | 502 | 502 | 768 |
| New bills only | 51/295 | 1,736 / 718,114 | 768 | 768 | 768 |
| Endpoint tickets | 10/10 | 112,852 / 112,852 | 51 | 51 | 61 |

A ticket exposes the same comparable pair for either direction of travel.
The second service changes the interpretation while preserving the order
structure. World counts certify answer uniqueness through complete pair
checks. A failed encoder causes whole-job refusal. No live field trial
or individual decoder throughput was measured.

The two fleet channels generated 5,442,970 and 2,738,976 bills. Encoding
every state once cost 8,466, 16,210 and 5,437 table bits respectively,
equal to direct. Repeating the attempted message for every world would
cost 2,527,740, 5,190,780 and 792,550 bits. Raw indexing would cost
5,190,780, 5,190,780 and 866,796. Only 2,716 bits of the masked total
belong to certified jobs. These exclude public receipts and setup.
Encoder output and .holo transport used restored XOR loans.

Synthesis used 28,513 program attempts and 41,516 register steps,
including 1,600 timed-out attempts. Archives were 37,495, 11,348 and
3,049 bytes. Checking survivors took another 24,420 attempts. The record
used 3.836 CPU seconds and 420,704 KiB process peak including setup and
controls. Synthesis with school generation took 0.158 seconds. Transfer
took 2.927 including simulation, with 0.046 learned and 0.060 direct in
the encoder and validation regions. These local timings omit the separate
proof and post-run checks. No speed claim.

## Checkpoint

Stop this panel. A useful next test would give the learner a way to
propose an additional observation when an unresolved pair survives its
own update forever. Test whether it identifies the need for asymmetry
without receiving a hand-selected distinguishing label. Require an
independent replan that removes the entire class of equivalent evidence.

Run `python3 -B -W error audit_thatch.py check`,
`python3 -B -W error thatch_identity.py` and
`"$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B thatch_proof.py`
here. The [proof check](thatch_proof.py) rejects a reversal of the edge
filter. The goal remains open.
