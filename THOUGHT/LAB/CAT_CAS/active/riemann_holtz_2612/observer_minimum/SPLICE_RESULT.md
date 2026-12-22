# Sharing the wire leaves two distinguishable futures

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_observable_splice
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error splice_check.py --verify && python3 -B -W error splice_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** The rotating-mask control lets any
number of components share seven bits of evolving state. The S5
outward and return components require all 14 bits together at this
interface. Even asking only whether the far turn closes separates
all 14,400 possibilities. The recursive implementation restored every
borrowed bit and retained linear workspace on balanced inputs.

[Plan at e98f179b9](SPLICE.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_splice.py)
· [Tests](splice_check.py) · [Independent replay](splice_audit.py) · [Receipt](splice_receipt.json).

The [board predecessor](../../../../_refactor/handoffs/KBQA-20261222050407.md)
found that the next write can be predictable while the next head
remains ambiguous. The AGS graph led back to [local versus global
consistency](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
Here we test whether the hidden differences survive **composition**
of the [folded streams](BUNDLE_RESULT.md). No hardware dependency.

## 1 · What must survive suspension?

A reusable suspended state must answer every suffix in its contract
without rereading the prefix. Histories can share a code exactly when
every allowed continuation gives the same observable response.
With N classes the fixed-width state needs ceil(log₂ N) bits. A
class index suffices abstractly, although computing its update can
cost extra. With d arbitrary borrowed bits, every class needs at
least 2^d distinct configurations if those bits must be restored.
Otherwise two seeds with the same future input would have to finish
in different ways from the same state. Distinct classes cannot share
a configuration either. This counting argument assumes no external
prefix information and a common future domain.

**Positive control.** A component XORs the low bit of its seven-bit
mask into each input and rotates the mask right. Rotation commutes
with XOR. Replacing both child masks by their XOR therefore preserves
the entire stream and the representation recurs unchanged. Seven
zero inputs reveal every mask bit. All 16,384 child pairs fell into
exactly 128 classes. Literal and folded outputs agreed over 70 ticks
each for 1, 2, 4, 8, 16, 32 and 64 leaves. Initial masks are read-only
here. A streaming fold takes k mask reads, k XORs from zero and an
index, then seven evolving bits plus I/O control. This compression
also works directly with no borrowed bits. It assumes no demand to
return each child's evolved phase separately.

**S5.** Let (p,q) be the two heads at a cut. For symbol x compute
(p′,v) by the outward rule. The reverse head before that reverse
step was q′ = q R(v)⁻¹. The return symbol y = v XOR nlR(q) uses
the head *after* the reverse step. Continue with (p′,q′). At the far
turn require p = q. Index all states by their current turn label if
requested, otherwise by one common label. Refine by successor labels
for both symbols and immediate outputs if requested. Induction gives
equivalence through each horizon. Unchanged partitions are stable.

| Future question | Classes | First separating horizon | Bits |
|---|---:|---:|---:|
| Outward stream alone | 120 | 8 | 7 |
| Reverse component alone | 120 | 6 | 7 |
| Composed stream | 14,400 | 9 | 14 |
| Turn equality alone | 14,400 | 13 | 14 |
| Composed stream and turn | 14,400 | 8 | 14 |

The horizon is the longest suffix needed among pairwise witnesses.
It does not mean one common word distinguishes every state. All
states are reachable from the identity pair and each has some
completion to the diagonal. For **two** folded pairs starting at
(e,b,b,c), all 510 nonempty words through length eight give 14,127
distinct output signatures across the 14,400 choices of (b,c).
Even the lower bound exceeds 8,192, forcing all 14 seed bits for
this reusable output interface. Remaining collisions are unresolved.

These are unrestricted suffix queries. Different heads may require
different legal completions. Neither reachability nor this test proves
that every separating suffix is legal for both on promised inputs.
The two-pair test concerns the seed description, not four arbitrary
live heads. No induction to all S5 algorithms follows.

## 2 · Can a recursive implementation do better?

Discover one return seed per pass by prepending reverse generators
to a product, just as in the flat bundle. Reinitialize each known
pair from adjacent seeds on the next pass. Split the known pairs
into balanced contiguous children. Left runs first. Its new heads
stay live while right advances and until the next column.

For source bit x and arbitrary D=d, latch x and set anchor a=d XOR x.
The current symbol is a XOR D. Each leaf replaces D by a XOR v and
then toggles D by nlR(q). Thus the next child reads y. By induction
the entire tree carries one encoded signal. Decode z=a XOR D, then
apply D ← D XOR x XOR z = d. Restoration is exact at every completed
column and at exit. Internal children deliberately hand off a changed
wire. No copy of the bank is kept separately, but x and a together
already determine d. Replacing the encoding with an ordinary clean
signal in the anchor slot saves one bit.

All 2,046 balanced inputs through width ten passed on both seeds and
clean relay, flat bundle and direct evaluation, including odd sweeps.
Disabling repair caused 4,086 detected bank failures in 4,088 eligible
runs. Two needed no correction. Flipping the root handoff when it
exists caused 4,062 turn failures and two wrong answers with valid
turns in 4,064 runs. Turn checks alone would miss those two.

## 3 · Cost, transfer and stop

All 55 additional balanced cases and seven fixed-width measurements
matched the full head and tape. Across the three sets the verification
observer checked 436,864 restored column boundaries on both seeds
combined. The independent audit uses tuple permutations and literal
sweeps to reconstruct all answer digests. It also checks the suffix
classes and resource arithmetic. The immutable harness passed the
differential and pruned scaling.

| Width = sweeps | Direct | Flat | Clean tree | Dirty tree |
|---:|---:|---:|---:|---:|
| 8 | 64 | 176 | 208 | 209 |
| 16 | 78 | 266 | 323 | 324 |
| 32 | 100 | 440 | 528 | 529 |
| 64 | 138 | 782 | 907 | 908 |
| 128 | 208 | 1,460 | 1,628 | 1,629 |

Hold width at 128 and double folded pairs from 1 to 64. Dirty peaks
are 138, 187, 257, 369, 565, 929 and 1,629 bits. Direct stays at
208. Flat starts at 137. The small-sweep saving over direct was
already available in the flat algorithm.

For m=floor(t/2), k=bit_length(max(w,t,1)), h=ceil(log₂ max(1,m)),
the packed dirty reservation is

    14m live heads + 7m seeds + (6k+68) driver + h(3k+4) frames + 1.

The driver follows the bundle's six indices, eight group registers
and twelve bits for data and control. Frames reserve two bounds,
split and return control. Leaf scratch is in the driver. Direct is
w+6k+32 including control, w+7 in the bare meter. Input, law and
write-only output are common. Python allocation, harness counters,
diagnostic callbacks and partition tables are outside the modeled
machine. No tables from the study enter the solver.

There are w(m+1) source reads, V=wm(m+1)/2 leaf visits, V−wm
internal calls, m(m+1)/2 turn checks, 68 inverse search comparisons,
and 2(V+wm)+m+w(t mod 2) group products. The solver initializes 3m
array slots, writes two heads per known pair per pass, updates two
heads per leaf and saves m seeds. Predicate reads total 2V+wm+w(t mod 2).
There are wm anchors, decodes and repairs each. Instrumented bank reads
and writes excluding observers are 2V+3wm and 2V+wm respectively.
At 128 this costs 8,320 source reads, 548,928 products, 557,056
bank reads and 540,672 bank writes. Direct copies 128 bits then
does 16,384 products and as many tape reads, writes and predicates.

The growing allocation G(m)=21m satisfies G(2m)=2G(m). Even erasing
the entire seed array from the accounting leaves 14m live head bits
in this construction. The apparent discount from paying for a common
driver only once vanishes proportionally. At t=w and T=wt this is
Θ(sqrt(T)) space and Θ(w³) work. Stop this branch. A genuinely
different contract could exploit only mutually legal futures or
reconstruct state by rereading. Neither benefit follows from sharing
a wire. No general space lower bound or catalytic separation.

Replay the two commands above beside this file. From moonshot_core
run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_splice.py`.

OFF-FRAME for a complexity crossing.
