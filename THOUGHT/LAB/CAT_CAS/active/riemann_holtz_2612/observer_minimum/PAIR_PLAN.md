# Disjoint pairs across a handoff

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B pair.py --verify
Research-Gate: diagnostic protocol for observer-minimum/012

OFF-FRAME for discovery. This finite communication experiment resolves
one ordinary pair index. Stage A sees an ordered pair of distinct
2,049-bit labels. Stage B receives two ordered pairs with four distinct
labels. Exactly one pair is the original in the original order. Emit
which pair. The second input arrives after the first stage. No output
before the handoff. Allow random rereads of A after the handoff and
count them. No side channel across stages. All private information
including any choice of control path counts against 2,048 clean bits.
Same 224 writable bytes and eight 32-bit general registers for every
arm, including SP. No extra stack in a method. Hold IF clear in the
freestanding guest. Use fixed addresses, no calls, stack access or
live data flags across the cut. Harness bookkeeping cannot carry data.

Stage A uses the low bit of the arbitrary tape byte to select one
label. Retain its 256 bytes clean and replace that bit with the extra
label bit. Stage B identifies the matching label, emits the pair number
and returns the rank within that pair to the tape. Preserve the other
seven bits. No clean snapshot. Test this single construction.

A direct protocol with zero rereads must give different states to any
two disjoint pairs, even on the subset of canonically ordered inputs.
In one state, the two-element sets are pairwise intersecting. They
share a center or fit a triangle. On N labels at least N-2 states are
needed. Removing s star centers from any coloring by at most N-3 states
leaves r=N-s labels and at most r-3 triangles to cover r(r-1)/2 edges,
which exceeds 3(r-3). Here N=2^2049, so even a single bit matters.
The obstruction relies on the promise. It does not apply to the
previous universal-continuation argument. Enumerate a small case.
Include the direct 2,049-bit upper bound in the proof only.

Measure direct methods that compare the first source label on demand,
probe opposite ends first, find a differing word of the two late first
labels then probe A once, and carry the first 256 bytes across the cut
with at most a final byte reread. Include a direct selective cache for
the beginning and end. Direct can exploit stable order, early exits,
packed reads, and free choice of when to read. No reread penalty beyond
actual QEMU costs. The direct envelope takes the fastest per boot and
cell. Verify actual source accesses by inspecting machine code and
simulating the known branches on the fixtures. No hidden table.

Six fresh reduced-priority headless QEMU boots 12121 through 12126.
Each boot has 1,024 jobs per family, rotating order and reversing on
alternate boots. Uniform independent labels, long common prefix,
and an adversarial case where the two first labels differ only in
their extra bit. Independent random side and dirty byte, matched
complemented tape and guard. Check all outputs, tape, input, adjacent
bytes and workspace guards. Force the transmitted bit wrong on the
last family with the first rank selected. Require a wrong answer.
The complemented runs must still pass. Exercise both ranks, both
sides and all 256 dirty bytes on small labels outside timing.

Include common workspace reset, dispatch, source access, encoding,
handoff, late access, result, exact return and exit. Record guest
verification separately and in combined ratios. Exclude fixture
construction, host replay, control runs, logging and boot from task
time. Report every arm and guest footprint under 61,568 read-only
bytes. The primary question is a worst-case zero-reread separation.
A zero-reread direct protocol within budget falsifies it. A separate
bounded timing test requires 5% lower total time after maximum deviation
from median in all strata. Removing a late read could save the entire
revisit, but direct can often skip most early work. One trial, no tuning.
