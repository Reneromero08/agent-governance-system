# A moving boundary computes the cost of a text edit

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B edit.py --verify && python3 -B edit_view.py
Research-Gate: diagnostic trial 030 · final-only scoring works · no advantage over packed direct comparison

[Watch the boundary move](edit.html) · [Frozen plan](EDIT_PLAN.md) · [Decision ledger](GOAL.md) · [Raw boots](edit_boots.json) · [Measurements](edit_costs.json)

**A moving staircase carries everything needed to score the alignment.** Feed the second
line in byte by byte. Each byte reshapes that staircase using the same
rule. Count the rises once at the end. This computed the exact minimum
number of insertions and deletions for all 480 scored pairs and 60 edge
cases. Zero dirty bits.

The field took **5.20 million guest ticks**, against 21.81 million for a
scalar row and **4.19 million for the fastest fixed direct method**.
That direct method first removed identical ends and then moved the same
boundary in different coordinates. It also deferred its score until the end.
The useful result is an exact representation that avoids evaluating
individual cells. This trial found no separate advantage for the proposed
carry rule or for delaying the readout relative to other packed methods.

## A real comparison

A diff tool can rank two changed lines by the cost of turning one into
the other. Substitution costs two. For example, in seed 33701 pair 1,

```text
def build(work,seed):
def build(work,seed,track):
```

21 bytes survive in order. Inserting the six bytes `,track` is optimal.
The implementation may swap axes to reduce word operations. Reversing
the direction exchanges insertions with deletions and preserves the cost.

The [input generator](edit_cases.py) uses byte lines from 24 Lab files
at revision `8d17165ca` in four related implementations, discover, source,
silence and future. It aligns equal line blocks and pairs replacements
in order across related files. These are genuine source lines. Pairing
is a reproducible sampling rule, not a human record of intended changes.
Each seed has 16 short replacements, 16 wider replacements, 16 independently
paired source lines, 16 source lines modified in one to four places and
16 synthetic repetitive pairs. There are six disjoint draws per source
family. Extra cases include empties, 31/32/33-byte boundaries, 64-byte
reversals, zero bytes and 255. Units are bytes. Scope is one exact score
on two buffers up to 64 bytes each. No alignment script, file-level
matching or Unicode segmentation is included.

## Where the computation happens

After j incoming bytes, let F(i) be the longest common subsequence
length for those bytes and the first i columns of the other line.
F(0) is zero. Each increase F(i+1) − F(i) is zero or one. Put the
increases in a bit vector S, low bit first. Its kth rise is the earliest
column where k matching bytes can end. This gives a complete boundary
for the next row, even when many different alignments reach it.

For every new byte, build a position mask M by comparing the raw input
lanes with the byte. Within each range after the previous rise through
the next old rise, the new rise is the earlier of the first match and
the old rise. A final open range can gain one rise. These ranges are
independent because each new match extends a subsequence from the
**previous** row. No row may use the incoming byte twice.

In the [guest solver](edit.c) V is the complement of S. Start with all
ones. Apply this rule in a 32- or 64-bit word, dropping overflow.

```text
V_next = (V + (V & M)) | (V & ~M)
```

A match in a run of ones starts a carry. The first matched position
becomes a zero. The carry crosses the rest of that run and fills the
old zero at its far end. The OR restores nonmatching ones. Positions
above the valid width can never affect a lower bit. The same recurrence
therefore works across word edges and with arbitrary high padding.

Lengths alone determine axis choice, loop count and memory access for
the field. There is no intermediate score test, control decision based
on V, or output until all incoming bytes have arrived. The sole final
decode counts the valid zeros of V. If that count is L, keeping those
L bytes takes n + m − 2L edits. Every edit script preserves a common
subsequence, so none can cost less. The demonstration reconstructs
intermediate states offline. QEMU runs digital operations on encoded
geometry. No physical analog process or catalytic restoration is claimed.

**Why the direct method catches up.** Write X = S | M. Since
(~S & M) = X − S, the addition term is X − 2S − 1 modulo the word
size. Complementing the update gives S_next = X & (2S − X).
That is precisely the simplified packed direct algorithm. Each method
uses the same information. Equal prefixes and suffixes can be included
in some optimal common subsequence by moving the first or last matched
position to the shared endpoint. Removing these ends reduces the grid
without changing edit cost. That saving is available to either encoding.

## Full comparison

The six direct alternatives are a scalar dynamic programming row, a
shift/subtract bit-vector, its simplified packed form, two packed forms
with shared ends trimmed, and a shortest-path search through eight edit
layers after trimming with a fully charged packed fallback. Every method
starts from the same raw slots. Packing includes each SSE2 comparison
and mask extraction. The candidate carries its state only in the solver.
Direct methods may inspect their partial results.

Mean guest ticks per pair across both timing orders. Lower is faster.
The last column selects a direct method retrospectively for each seed
and family. It is a demanding benchmark with no charge for selection.
The fixed column uses a single method, trimmed simplified packing, for
all cases.

| Group | Scalar | Field | Fixed direct | Best per block |
|---|---:|---:|---:|---:|
| Short changes | 23,458 | 8,523 | 6,534 | 1,723 |
| Wider changes | 27,118 | 21,034 | 17,606 | 4,052 |
| Independently paired | 44,527 | 6,852 | 5,714 | 5,497 |
| Near copies | 47,360 | 7,540 | 3,301 | 3,265 |
| Repetitive | 84,741 | 10,203 | 10,482 | 10,121 |

| Method | Total ticks | Packed rows | Byte lanes compared | Trim checks |
|---|---:|---:|---:|---:|
| Field | 5,198,500 | 19,498 | 1,135,808 | 0 |
| Scalar row | 21,811,648 | 0 | 0 | 0 |
| Shift/subtract | 7,329,570.5 | 19,498 | 1,135,808 | 0 |
| Simplified packed | 5,101,671 | 19,498 | 1,135,808 | 0 |
| Trimmed field | 4,227,250 | 14,641 | 789,728 | 5,884 |
| Trimmed simplified | 4,189,047.5 | 14,641 | 789,728 | 5,884 |
| Short path with fallback | 5,483,677.5 | 12,827 | 707,136 | 5,884 |
| Retrospective direct | 2,367,241.5 | 14,777 | 794,080 | 5,716 |

The scalar method evaluated 979,322 cells. The path method also paid
for 12,593 diagonal visits, 15,924 byte checks along those diagonals
and 373 fallbacks. The field spent 24.1% more than the best fixed
method and 2.20 times the paired direct total. The trimmed carry method
itself won 17 of 30 paired blocks. No group cleared the frozen 5%
margin after subtracting maximum deviation from its six-seed median.
See [paired results](edit_pairs.json) and [gate](../../../../_research/gates/observer-minimum/030.result.json).

Early timings vary substantially, especially in the first two groups.
The first pass cost 7,494,239 ticks for the field and 6,076,251 for
trimmed simplified packing. The second pass alone cost 2,902,761 versus
2,301,844, still 26.1% higher. Treat that split as a sensitivity check.
A retrospective choice can avoid first-use costs by picking another
method. The 2.20 ratio is not an expected deployment slowdown. These
are elapsed QEMU ticks, not retired instructions or native timings.

## Accounting and verification

- Six ordinary and six metered headless boots under QEMU 10.2.1 and
  GCC 15.2.0 with reduced host priority. Each pair runs in opposite
  orders, then with both lines reversed, changed slack and complemented
  guard words. The two timing passes include cold starts. No training.
- The [guest](edit_guest.c) times dispatch, reading the lengths and
  bytes, conversion, all arithmetic, trimming, path search, fallback,
  clearing working arrays, final decoding, publishing and grading.
  Each line occupies a readable 96-byte slot so a shifted vector load
  stays inside the slot. Padded lanes count. No precomputed match masks.
  Input selection and slot preparation, boot, enabling guest SSE2,
  guard handling, metering and serial reporting are shared harness work.
  Fixture preparation including expected scores took 0.217 s, builds
  2.800 s. Boot through exit including all tests and reporting took
  1.203 s ordinary and 1.282 s metered.
- Maximum solver space across methods was 228 clean bytes ordinary
  and 236 metered including call frames, eight general registers, two
  SIMD registers and answer. The field alone has no nested frame and
  fits 116 bytes. Maximum read-only load including fixtures and all
  code was 45,056 bytes. The harness owns the timer, serial stack,
  seven diagnostic counters and separate 4 KiB guard. No dirty storage
  was used. Static builds and all twelve executed image hashes checked.
- The [host audit](edit_audit.py) independently reconstructed optimal
  increasing match positions and checked every boundary prefix. It
  also exhausted 16,129 binary string pairs through length six on the
  host. The [replay](edit.py) verifies all 25,920 guest records including
  controls, raw timings, work counts and input hashes. Removing carry
  propagation broke 446 of 480 scored answers, including all 96 repetitive
  pairs. All seven valid methods agreed under every input transformation.

**Decision.** Stop tuning this representation. The complete computation
can run without decoding an intermediate score. A competitive direct
algorithm can do that too. Changing coordinates alone cannot establish
an advantage when both updates are algebraically identical.
