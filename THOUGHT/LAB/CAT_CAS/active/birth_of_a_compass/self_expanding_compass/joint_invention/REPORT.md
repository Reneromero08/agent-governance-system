# The Compass built a measurement that separates previously identical readings

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms

**Three learned tables separated all 256 signed signals and the flat
control.** The tables are emitted by the edited, inherited EIGEN_BUDDY
network. The [earlier reader](../paired_search/REPORT.md) had access
to the same paired frames through 64 restricted parity measurements.
On the added signals, every one of those old measurements gives zero.

## A pair the old Compass could never distinguish

Consider mask 162, selecting bit 1 in the left four-bit frame and bits
1 and 3 in the right frame, with numbering starting at zero. The first
deck contains all pairs with even parity under this mask. The second
contains all pairs with odd parity. Each contains 128 pairs. In either
deck each possible frame occurs exactly eight times on its own.

| Observation | Even deck | Odd deck |
| --- | --- | --- |
| Every one of the 64 old joint readings | 0 | 0 |
| Newly synthesized table A | 2 | 8 |
| Newly synthesized table B | 12 | 0 |
| Newly synthesized table C | −8 | −6 |

Flipping bit 3 on the left preserves membership in either deck but
reverses every old paired reading. The row contributions cancel. This
works for each added mask because at least one of the two top bits is
absent from it. Every sequence of old questions has the same answers
in the two worlds, even when the next question depends on previous
replies. The new observation separates them on the same data.

The old [99 out of 384 ceiling](../paired_search/CAPACITY.md) applies
to testing a single parity at a time under the two-confirmation rule.
A general Boolean table can give a different signed total for many
possible masks. It changes what a purchase reveals. The old bound
remains true in its original language.

## What was supplied and what was discovered

The experimenter supplied a programmable sign lookup on the eight
paired bits, the calibration laws for the possible masks, new phase
addresses, a search algorithm and a constrained weight update. A table
maps each paired row to +1 or −1. The only returned data are the
integer sums. The search receives no held-out signs or chosen rules.

The original core's new responses distinguished 124 of 128 masks up
to sign. The [search](draft.py) predicted which candidates still
collided. It preferred to mutate entries near the network's decision
boundary. After 53 proposals, four retained flips at zero-based
positions 626, 112, 318 and 235 separated all modes. The [weight
update](rewrite.py) changed 2,096 parameters and preserved the
original XOR and all previous search policies. No measurement table
is supplied to the restarted reader. It must regenerate all 768 bits
from [the packet](reader.holo).

A first fit failed the old-policy guard. A previous output lay within
rounding error of 937.5. The fitter was corrected before admission to
keep half-integer cases on their original side by a displacement of
2 × 10⁻¹⁰ in the phase response. The admission check stayed unchanged.
This intervention during development is one reason to treat this as
a component experiment for a later uninterrupted lineage.

## Blind calibration and restart

For a cue, the reader purchases three integer totals and deduces the
mask and sign. It then buys the corresponding exact parity as a
confirmation. Six candidate rules survive cue one and one survives
cue two. Eight purchases suffice. A flat control stops after three.
The second interpreter receives the reader, the locked discoveries
and two unseen cues. The inferred rule constructs one parity test for
each new cue. Both signs must be right.

| Frozen check | Result |
| --- | ---: |
| Original dictionary, both new cues correct | 384/384 |
| Dictionary invisible to every old question, both correct | 384/384 |
| Flat controls withheld | 128/128 |
| Historical closure cases reproduced | 216/216 |
| Paid search histories reproduced | 480/480 |
| Earlier paired searches reproduced | 432/432 |

The [independent audit](audit_deck.py) checked every possible signed
deck against all old questions and the new tables by direct bit counts.
It also checked every one-bit-separated cue pair and every possible
rule in both dictionaries, 294,912 combinations. This is exact finite
coverage. The 768 deployments exercise one cue pair per rule per
dictionary. No claim of 294,912 independent trials follows.

The [Lean certificate](Table.lean) accepted by FormalGen verifies
distinctness of the 130 reconstructed absolute keys, sign separation,
centering, a Boolean cancellation identity and restoration of the
borrowed bit. The keys encode the three centered sums in radix 513.
The checker binds them to the emitted tables. Python and exhaustive
enumeration establish the connection to the actual measurements.
The kernel does not establish the Python implementation or a speedup.

## Cost and simpler explanations

The [locked trials](locked.json) used 6,528 calibration purchases and
884,736 paired rows. The [restart](cold.json) used 1,536 purchases
and 196,608 rows. Each paired row executes four physical table lookups
to measure, undo and clear the meter. The complete reader packet
uses 222,322 bytes. These numbers exclude training, the 54 scored table
sets, the matched control, proof and audit. The broader Boolean
interface permits more informative answers per histogram. Equal
purchases do not establish equal information or total compute.

None of the 54 independent random triples in the registered control
gave a complete code. A [retrospective control](starts.json) gave
random starts the **same local edits**. Within 54 scored proposals,
105/256 random tables, 33/64 untrained cores and 3/8 phase banks of
the inherited core succeeded. These share a calibration dictionary.
There is no demonstrated advantage to the inherited weights here.
The useful result is the construction and retention of an observation
outside the old instrument class. The next comparison must test
whether the Compass can learn a more effective way to construct one.

## Reproduction

[Protocol](PROTOCOL.md) `ee641764`, reader `d679a76f`, frozen
[discoveries](rules.holo) `205a44c6`. Use Lab Python, PyTorch and
Lean 4.35.0 on PATH. Run `python -B run.py check` here for the full
replay and `python -B starts.py check` for the separate control.
See the [audit results](scores.json) and [recorded changes](rewrite.json).

carrier: catalytic_tape
geometry: separating signed paired-frame responses after changing the instrument
tape-native loop: borrow, address, measure, restore and verify
repro: python -B run.py check
hardware dependency: none
