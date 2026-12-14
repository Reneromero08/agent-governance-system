# Five bits choose. Eleven suffice and are necessary to finish.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_codes.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, certify the joint cost of choosing a probe and recovering a vote
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 histories with shared tables and fixed-length one-way memory

A controller for the full four-port problem needs **exactly 11 bits**
of fixed-length memory if it must both select a useful final probe
and recover the vote after the first transcript disappears. When
every permitted first probe leaves a 50/50 vote after every possible
reply, the answer is **exactly 10 bits**. The [earlier five-bit
result](REPORT.md) measured only the choice of probe.

These are widths of a single message between two stages. The sender
and receiver share the rules and arbitrary fixed tables. The
[constructions](joint_codes.holo) are finite mathematical controls
built after the [independent suite](FOUR.md). The neural reader
has yet to learn this joint encoding.

## The game

The hidden frame f and every permitted probe p are signed permutations
on four coordinates. A probe returns f p f⁻¹. The vote is one if
the first two signed entries of f have positive product, zero otherwise.

The sender sees the first probe p and its reply, then emits a message
before knowing the next menu. The receiver has the message and a
menu of two distinct probes. No other first-stage input is available.
It may take one reading and must recover the exact vote whenever
at least one probe in the menu is globally resolving after p.
A globally resolving pair determines the vote for **every** frame
from the two replies. The upper construction can also refuse before
spending when neither option is globally resolving. The lower bound
does not require a refusal rule on these menus.

The guarantee covers every permitted first action, every possible
reply and every such menu. The balanced variant restricts only the
first action. Balance uses the uniform prior. No guarantee is made
for a different game where menu choices depend on a private hint,
the first transcript is still visible, or an error rate is allowed.

| First actions | Histories | Distinct sets of possible frames | Incompatible histories | Constructed messages | Bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 384 | 11,366 | 2,419 | 1,570 | 1,993 | 11 |
| 224 balanced | 5,190 | 1,119 | 700 | 991 | 10 |

The minimum number of messages may lie anywhere between the two
middle bounds. Their ceilings in binary agree in each row.

## Why two histories can be forced apart

Take two histories A and B. Each leaves a set of possible frames.
Suppose a second probe works globally after the first action of A,
but on the **union** of their possible frames it can return the
same reading for two opposite votes. Suppose a probe working after
B has the same defect on the union.

Put those two probes on one menu. Each history is entitled to a
correct answer on that menu. If the sender gave both the same
message, the receiver would pick the same probe. Whichever it picks,
one reading now has two incompatible answers. If the two witness
probes coincide, pair that probe with a different constant probe.
Both the identity and its negative give constant readings, and the
union already contains opposite votes.

This establishes pairwise incompatibility without assuming the
second action is determined by a ranking. The [separate checker](check_codes.py)
verified that argument's hypotheses on 1,231,665 pairs in the full
packing and 244,650 pairs in the balanced one. Thus 1,024 and 512
messages respectively are insufficient.

## Why one more bit works

The [builder](make_codes.py) keeps a common set of globally resolving
probes in each message class. It merges histories only if every
such probe still determines the vote across the union of their
possible frames. The receiver can therefore pick a resolving
menu item from the message alone. It intersects the class with
the frames giving the final reply and reads their common vote.

The builder used the existing Lab signed group. A second program
reconstructed every history by Neon's independent multiplication
and conjugation implementation. It checked all class memberships,
the shared winning sets, and the absence of a contradictory vote
for every feasible second reading. The full table has 4,244,996
reachable code, probe and reply combinations. The balanced table
has 2,473,216. This is a memory versus shared-computation result.
Neither table fits in the message itself.

The two new decoders were then tested on the already scored 24
four-port tasks without disclosing the first transcript to the
receiver. Each answered 20/20, refused 4/4, spent 20 readings,
made zero false certificates and restored all 24 tapes. No claim
of a second blind test follows from this replay.

## Evidence

Run `python -B run_codes.py check` from this directory with the
Lab Python and Lean 4.35. The [independent enumeration](joint_check.holo)
provides the numerical bounds. [Lean](Joint.lean) proves the
decoder conflict, menu argument, constant padding and bit arithmetic
conditional on those bounds. FormalGen's statement lock rejected a
changed numerical hypothesis. The [proof receipt](joint_lean.holo)
covers the five lemmas. The finite enumeration is executable Python,
outside the Lean kernel.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with the chosen code and final reading, read, undo and verify SHA-256 restoration
repro: python -B run_codes.py check
hardware dependency: none
