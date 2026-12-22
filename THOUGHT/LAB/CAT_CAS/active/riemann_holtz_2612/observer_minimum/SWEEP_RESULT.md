# Which sweeps can the S5 solver skip?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: relative_sweep_return
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error sweep_check.py --verify && python3 -B -W error sweep_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · C-Wall 2 stays open.** One live row suffices to detect an
exact return to the initial state and skip whole sweeps. The additional
test for a changed head produced no skips under the original law.
The one borrowed bit was always restored. Direct evaluation matched
every skip with fewer checks and less storage.

[Frozen plan](SWEEP.md) at 7dc0451e5 · [Solver](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_sweep.py)
· [Checks](sweep_check.py) · [Independent audit](sweep_audit.py) · [Receipt](sweep_receipt.json).
The AGS graph pointed to the [prior board card](../../../../_refactor/handoffs/KBQA-20261222032138.md)
and [global consistency work](../../c_wall_2_multitape/catalytic_2026/PHASE_CANCELLATION.md).
The [local jumps](DEMAND_RESULT.md) reuse transitions within sweeps.
Here the geometry is a left translation of the head across a complete
block of sweeps. Hardware dependency is none.

## 1 · A limit at every positive width

Each cell multiplies head p on the right by a generator chosen by side
and input bit. A relabeling F preserving these transitions must satisfy
F(pa) = F(p)a on all four generators. They reach all 120 group elements
from identity e, so F(p) = F(e)p. Of these translations only identity
preserves both flip predicates everywhere.

A weaker test suffices. Suppose r even sweeps take (e,x) to (g,x).
Keep two 120-bit sets of post-update heads, one per direction.
For another copy starting at h=g, require f(hp)=f(p) at every recorded
head p for its side's predicate f. By induction every input bit and
write agrees and every head is left translated by h. The end is (hg,x).
Check successive powers until failure, the time limit or identity.
At identity the cycle closes and only a modular remainder is needed.
The sets keep neither visit order nor row history.

**Theorem for r=2.** No nonempty source under this S5 law passes even
the first copy test. To see this, fix the target g and read columns
left to right. The pair (a,b) starts at (e,g), tracking the incoming
forward head and the outgoing reverse head at the near edge.
For a source bit u compute forward head l and intermediate bit v.
Require v XOR fR(b) = u. Require agreement under g at l for the
forward predicate and at b for the reverse predicate. Advance to
(l, b times the inverse of the reverse generator for v).
The far edge must be diagonal because the two sweeps meet.

Exhaustive closure over all g reached 185 states counting g as part
of the state. The only productive state was the empty start at g=e.
**No reachable edge led to any diagonal**, including that start.
Requiring all powers reached 163 states with the same obstruction.
The [audit](sweep_audit.py) checked the edges by forward permutation
evaluation and a reverse index independently of inverse arithmetic.
The 128 width counts per test are all zero. Among 2,046 words through
width 10, eight returned the tape after two sweeps. Predicting (g²,x)
at sweep four failed on all eight. Longer blocks and shortcuts with
different intermediate writes fall outside this theorem.

## 2 · Exact restoration and positive controls

The solver saves the seed d and toggles its borrowed bit by old XOR new
on each executed write. It holds d XOR parity(x) XOR parity(live).
A match only authorizes a full equality scan, from the end selected by d.
Every certified block returns the row, preserving this invariant.
XORing source and live bits into the bank at exit therefore restores d,
including on failed searches and after a residual sweep. A clean solver
can use the saved seed slot for parity instead. Simply copying the saved
seed back would also work here. We charged the frozen full repair scan.

With t=w at widths 1 through 14, all 65,532 seeded evaluations agreed
with the complete oracle head and row and restored the bit. Per seed,
18 eligible prefixes returned the row. Only one led to a skip, the
[known width-14 input](ENDPOINT_RESULT.md). Exact-cycle direct skipped
the same eight sweeps. Across the small inputs per seed the candidate
paid 5,603,235 group products and 5,603,260 predicate reads. Exact-cycle
direct paid 5,603,210 of each. Treating parity as equality broke 836
seeded answers. Ignoring drift broke 32. Omitting repair left 32,402
banks changed. No period or census enters the solver.

| Control | w | Executed / skipped sweeps | Products | Predicate reads | Direct products |
|---|---:|---:|---:|---:|---:|
| Known exact cycle | 14 | 6 / 8 | 84 | 84 | 84 |
| Known exact cycle | 124 | 4 / 120 | 496 | 496 | 496 |
| Flip predicates zero | 14 | 2 / 12 | 130 | 220 | 32 |
| Flip predicates zero | 124 | 2 / 122 | 532 | 808 | 257 |

The zero-predicate control changes the law on the same two words.
Both heads drifted. The verifier examined 960 and 480 mask positions
respectively. Direct can form one trip product and power it by squaring
without predicate reads. At width 14 even ordinary replay would need
only 196 predicate reads. The controls are excluded from fresh evidence.

## 3 · Transfer and cost

Eight fresh words per width from Random(22132817), low bit first, plus
zero, one and alternating per width. Both seeds restored and every full
answer matched. All 55 inputs executed all 2,728 sweeps per seed.
The independent replay checked every eligible prefix against actual
writes, as well as the small census.

| w | All 11 raw cells | Prior local cells | Adaptive clean bits | Exact-cycle clean bits | Prior local clean bits |
|---|---:|---:|---:|---:|---:|
| 8 | 704 | 674 | 322 | 80 | 15,594 |
| 16 | 2,816 | 2,554 | 338 | 96 | 15,602 |
| 32 | 11,264 | 10,268 | 362 | 120 | 30,994 |
| 64 | 45,056 | 32,318 | 402 | 160 | 31,026 |
| 128 | 180,224 | 111,068 | 474 | 232 | 61,826 |

Each executed cell costs one product, one predicate read and one tape
read and write. Ordinary, matched clean, exact-cycle and adaptive each
paid 240,064 products and as many predicate reads. Adaptive also paid
240,064 mask updates and parity updates per seed. Of 682 eligible
prefixes, 357 passed parity. Equality read 643 or 678 pairs depending
on orientation. No row returned, hence no translation checks. Each
comparison of a visited head would add one product and two predicate
reads, plus one product per explicit power step.

All solvers load 2,728 source bits and emit the full rows and heads.
Repair reads another 2,728 source/live pairs per seed. Total source
reads were 6,099 and 6,134 against matched clean 3,371 and exact-cycle
2,746. The latter scanned just ten prefixes. The prior local solver
paid 156,882 cell evaluations plus block lookup, packing, unpacking
and an initially zero table of 240 times 2^k entries of 16 bits per
query. Each full block accesses one slot and writes it on a miss.
Tails run cell by cell. The receipt separates hits, misses and tails.
These are operation counts, with no wall-time speed claim.

The logical meter reserves w live bits, eight indices of bit length
max(w,t), four seven-bit head registers and twelve flags, plus two
120-bit masks initialized empty and two control bits except in cycle
mode. Matched clean has the same reservation. Adaptive adds one dirty
bit. The input, streamed answer and common immutable S5 law are separate
from workspace. No input-dependent preprocessing or replay is free.
Python object sizes are outside this packed accounting. The unchanged
harness reported 323 to 475 total bits and PRUNED_NO_SUB_SQRT_SCALING.
At t=w the live row alone costs sqrt(T).

**Stop.** This mechanism needs the row to recur before it can exploit
the head symmetry. No fresh row did. Improving the filter cannot create
a return. Neither the all-width lemma nor the finite transfer test
rules out a way to predict a genuinely changed row.

OFF-FRAME for a complexity crossing.
