# Can the bank choose its next interaction?

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B dirty_feedback.py --check
MOONSHOT_BRANCH: dirty_feedback
CORE_TARGET: balanced_s5_pingpong, C-Wall 2
BRANCH_STATUS: PRUNED
Research-Gate: diagnostic theory and a single full-output falsifier, no tuning

## Frozen question

Allow mixed feedback, which the [commuting theorem](TEMPORAL_REUSE.md)
excluded. Feed the updated dirty state directly to the next S5 dispatch
while regenerating each column from read-only input. Never retain a
written row. Is this enough to avoid any other linear frontier? Compare
against ordinary dispatch on the same walk and a direct rolling row.
Charge routing, addresses, return information, rereads, generated operations,
output and restoration. The full head and all final bits must agree for
every starting bank. A linear term or a direct match stops this route.

One implementation. First bound the amount of usable history when the
bank must be closable locally, and try to disprove tightness with a
decoder collision. Check every local head, direction, orientation, bit
and three-bit seed. Check all inputs at balanced widths 1 through 8 and
all seeds. Fresh cases at widths 9, 13, 19 and 31 include odd and even
sweep counts and all seeds. Test loss of feedback, lost correction, and
return without a history label. Run the unchanged full core through
128. No new favorable oracle or parameter search. Stop here even if
local self-routing works. No QEMU claim.

## Outcome

The bank chooses real operations and helps produce its next selector.
The test emits the entire S5 output without a mutable tape row. The
input and the stored sweep heads still determine the logical transition.
Replacing feedback by direct selection gives the same answer more cheaply.
The implementation retains t group states for t sweeps. With w=t and
T=wt this alone is 7 sqrt(T) bits. Prune this implementation for C-Wall 2.

[Core candidate](../moonshot_core/candidates/cand_s5_feedback.py) ·
[Tests](dirty_feedback.py) · [In-place receipt](dirty_inplace.json) ·
[Independent checks](feedback_audit.py).

This addresses the [prior handoff](../../../../_refactor/handoffs/KBQA-20261224083641.md).
The AGS graph returned the [CatOS search](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/wall3_dreamteam_t12_t13_v412.py)
and [Neon's test](../../../../_refactor/handoffs/NEON-20261223193130.md).
Neither supplies a row-free S5 simulator. The actual starting points
are the Lab's [two-bit recursive predicate](../../riemann_holtz_2612/observer_minimum/ADAPTIVE_STACK_RESULT.md)
and [reversible walk](../../riemann_holtz_2612/observer_minimum/REGEN_RESULT.md).
The former used a dirty condition to skip child calls. The latter already
eliminated the row by storing heads. This test changes how the walk
chooses an operation and transports the intermediate symbol. It gives
the plain walk identical access and counts the cost of keeping the heads.

## 1. How much of an instruction stream can a bank supply?

Consider any deterministic halting simulator with a read-only input x,
arbitrary d-bit initial bank z, and at most 2^c possible non-bank
configurations at a specified dispatch point. Include program location,
all live values, head positions, controller, stack, any accessible
output state and an accessible clock. The bank must be returned exactly
for every x,z. Count only real occurrences of this dispatch point.
Let N_a(x,z) count those occurrences selecting instruction a. The
selection may use the complete configuration and up to b further binary
input probes per dispatch. There is no bound on rereads between dispatches.
Count a currently visible input symbol among those probes or in c.

**Dispatch bound.** For a finite input length, with a uniform average
over starting banks and a separate maximum for each instruction,

    sum over a of max_x E_z N_a(x,z) ≤ 2^(c+b).             (1)

Fix x. No complete dispatch state repeats on a halting trajectory.
Two seeds reaching the same state, even at different times, would have
identical futures and could not return different seeds. This is the
[earlier clock argument](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md#replay-cannot-be-an-invisible-clock).
Now choose a possibly different maximizing input for each instruction.
One configuration can contribute at most once to each such input's
count for its instruction. Across inputs its depth-b binary decision
tree has at most 2^b possible instruction labels. Count configuration
and label pairs and divide by 2^d. This proves (1) even with feedback,
variable stopping and different schedules for different seeds.

If each of D distinct operations must be selected at least L times
on average on some input of its own, then c+b ≥ log₂(DL). This is a
joint restriction on instruction diversity and reuse, even if no
single input requires all D operations. It measures labels that cause
different dispatches. One may not count different eventual outcomes
as distinct instructions while allowing extra uncharged input access.
A common instruction with unrestricted later processing can do much
more. For a single fixed visit per seed and no side state or probes,
the live bank is a permutation of the initial bank for each input.
A decoder seeing that bank alone therefore has the same distribution
on every input. Its exact input-dependent logical choice cannot come
from that bank alone. No general space separation follows.

## 2. Generate the physical operations online

A column takes original input bit x. Write the dirty bank as z in
0..7 and its low bit as parity(z). Keep a fixed clean tag
h = x XOR parity(z at entry). At each layer the logical incoming symbol
is h XOR parity(z). The solver never stores a row of these symbols.

For a walk aligned with the layer let G₀,G₁ be its S5 generators. For an
opposed walk use their inverses. The bank's middle bit selects the first
generator G_j. Multiply the current head by G_j. If h XOR parity(z) XOR j
is one, multiply by the right correction G_j⁻¹ G_(1−j). The product
is exactly the required generator in either case. The first operation
uses the current dirty state alone. The conditional correction uses
clean side information. This is a physical routing choice, not a
prediction of an otherwise unavailable logical symbol.

The post-step head p is the **new** head when aligned and the **old**
one when opposed. If the layer's flip predicate holds at p, apply the
reflection

    J_a(z) = 1 + 2a − z mod 8,     a = p mod 2.

Otherwise leave the bank alone. Both reflections toggle the low bit.
Their two compositions translate by +2 and −2 respectively. They do
not commute. The new bank selects the next generator. Its low bit
together with h now carries exactly the written bit. This proves the
column step by induction, for every incoming seed and layer count.
Fresh logical symbols need no stored per-layer instruction list.
The movement schedule and controller are still supplied.

For the full walk maintain one head per reconstructed sweep. A scan
advances the newest layer and moves the older heads either forward
or backward. At each turn the last head starts the next sweep. Induct
on scans using the column rule. For an even number of sweeps make
one extra forward pass to emit bits in order, retaining the terminal
head separately. Write-only output is never read to generate a choice.

### Exact return and the price of forgetting

Track a two-bit residue r starting at zero. On each reflection update
r to a−r mod 4. If e is the parity of the number of reflections, the current
bank equals

    z = (−1)^e z_initial + e + 2r mod 8.

Substitution proves the invariant. At the end y = h XOR parity(z)
is the output bit. Thus e = x XOR y and the inverse is
(−1)^e (z−e−2r) mod 8. One write restores the bank before moving the
input head. No seed snapshot, trajectory, or speculative replay is
read by the solver. The tag and residue together have as many bits as
the bank. This procedure does not compress the seed for free.

**Two additional bits are necessary at this particular return interface.**
Give the decoder width, position, scan, direction, x,h,y and final z,
but no earlier history, neighboring head vector, or extra source reads.
In the third scan at width eight, column six (zero based), all four
following histories reach x=0,h=0,y=1,z=3 while requiring different returns.

| Input in traversal order | Required seed | r |
|---|---:|---:|
| 00000001 | 0 | 1 |
| 01000000 | 2 | 2 |
| 00011100 | 4 | 3 |
| 00000100 | 6 | 0 |

[Independent chronological replay](feedback_audit.py) obtains the
original seeds by reversing individual reflections in the ordinary
forward sweeps. Four distinct answers for one visible tuple require
four labels. The formula above attains the bound. A decoder allowed
to access other retained heads or reread the input has more information.
The bound does not apply to it. Using only J₀ also avoids r, since
only the parity of its uses matters.

### Why the selector cannot learn here

For a fixed input the logical post-heads, flips and reflection types
are independent of the starting seed. The dirty state at each layer
is therefore a permutation of all eight seeds. The first generator
selected by its middle bit is correct on exactly four. The other four
need a correction. This is an exact all-seed average, not a runtime
guarantee for an individual seed. A single-reflection control and
ordinary direct dispatch both compute the same logical map. The
noncommuting history changes the path but adds no required answer
information in this design.

## 3. Full costs and controls

Let E be one for even t and zero otherwise. There are A=w(t+E)
column visits, A−w rereads of immutable symbols and
V=w(t(t+1)/2 + Et) layer operations. Each operation reads and rewrites
one seven-bit head. Each column uses one tag initialization, one
return and one input read held for that column. There are V first
products, exactly V/2 corrections on average and at most V corrections.
With F actual flips there are F dirty reflections, F residue updates
and A return writes. There are V head predicate evaluations. The
scalar bank code does two reads per layer for dispatch, another on
a flip and three per column for initialization, output and return,
excluding test instrumentation. Count F+A bank writes even when
the final value happens to be unchanged.

The input head travels (w−1)(t+E) cells if it stays at the end between
scans. On a serial work tape the head vector can be traversed in order
and rewound every column in O(V) head movements using fixed-size slots.
There are also t initializations and turn copies and w+7 output bits.
A binary counter implementation can add O(log(w+t+2)) time per
operation. Hardware time is not inferred from Python times.

The charged working register budget is

    7t + 6 bit_length(max(w,t,1)) + 56 + 12 + 2 + 3.

The six fields cover dimensions, scan, depth, column and layer. Eight
seven-bit scratch fields cover active heads, generator labels, intermediate
products and return arithmetic. The fixed 12 bits include the held
source, tag, direction, flags and control. Add the two-bit residue and
three borrowed bits. The ordinary walk replaces the tag by the signal
and needs neither extra field. The single-reflection implementation
does not need a dynamic residue. These are explicit logical reservations
for a register implementation. No Python object-size claim is implied.
On fixed work tapes exclude addresses already derived from those indices
or charge a further O(log(w+t+2)) bits if separate head registers are
used. No host call stack grows with the number of layers.

The read-only S5 multiplication and two predicate tables are shared.
In packed form they cost 120²·7 + 240 bits. The live walk has 16
additional seven-bit program constants (112 bits) for both directions
and corrections, independently derived and checked. Plain uses eight
of those labels. No input-specific tables or compilation. The final
Python tuple is an output adapter. Add w+7 bits to each budget if the
recipient requires a second writable copy. Only the direct algorithms
have a mutable row. Test logs, tracking bank, independent reference
and trace witnesses are outside the solver.

| w=t | Direct row and head only | Matched direct row | Plain walk | One reflection | Live feedback |
|---:|---:|---:|---:|---:|---:|
| 8 | 15 | 63 | 148 | 151 | 153 |
| 16 | 23 | 77 | 210 | 213 | 215 |
| 32 | 39 | 99 | 328 | 331 | 333 |
| 64 | 71 | 137 | 558 | 561 | 563 |
| 128 | 135 | 207 | 1,012 | 1,015 | 1,017 |

At 128 the live walk has 1,014 non-dirty bits and 3 dirty bits.
896 bits are the sweep heads. Input reads are 16,512 versus 128 for
the matched direct solver. It performs 1,609,728 group products on
average over the eight seeds versus 1,073,152 for the plain walk and
16,384 for the matched direct row. The immutable harness returned
PRUNED_NO_SUB_SQRT_SCALING with marginal 7.0938. At that width the
in-place replay traced 3,632 Python bytes for the live walk and 3,168
for the matched direct solver, excluding pre-existing tables. These
runtime-specific peaks are printed separately. The original direct
meter counts only w+7. Both versions of the direct comparison win.

### Did the feedback actually do anything?

| Test | All small inputs | Fresh cases | Total |
|---|---:|---:|---:|
| Complete initial-bank runs | 4,080 | 512 | 4,592 |
| Successful column returns | 228,880 | 210,432 | 439,312 |
| Physical bank value changes | 676,240 | 1,675,280 | 2,351,520 |
| Changes to first generator within a column | 113,632 | 380,320 | 493,952 |
| Freeze bank updates, wrong output | 4,064 | 512 | 4,576 |
| Omit correction, wrong output | 4,068 | 512 | 4,580 |
| Lose residue, wrong output | 0 | 0 | 0 |
| Lose residue, wrong bank at some boundary | 4,016 | 512 | 4,528 |
| Lose residue, wrong bank at end | 3,088 | 416 | 3,504 |

Every live, plain and single-reflection answer matched. Every live
and single-reflection return matched even internally. In the live
runs there were 3,876,304 dispatches and 1,938,152 corrections.
Freezing the state breaks the encoding. The functioning single-reflection
and plain controls prevent interpreting that failure as evidence that
noncommuting dynamics are necessary. All 7,680 individual head, side,
orientation, bit and seed cases matched independent permutation composition.

The [initial receipt](dirty_feedback.json) used a local register and
wrote the caller's bank on return. The [current implementation](../moonshot_core/candidates/cand_s5_feedback.py)
updates the caller's bank in place at every reflection. The authoritative
[in-place receipt](dirty_inplace.json) also checks writes. The independent
audit checks all current source hashes and matches earlier numerical
results without counting the first run twice. Both use the same logical
model. Widths 1–8 exhaust all inputs. At widths 9, 13, 19 and 31 we
used two constant strings, one alternating and five reproducible random
inputs, both t=w and t=w+1, and all eight seeds. The unchanged core
uses its own ten inputs and a fixed starting bank. General correctness
rests on the induction, not extrapolation from the finite tests.

    python3 -B -W error dirty_feedback.py --check
    python3 -B -W error feedback_audit.py
    python3 -B ../moonshot_core/core_wall2_harness.py ../moonshot_core/candidates/cand_s5_feedback.py

**Stop.** On-the-fly operation choice is possible. The clean tag,
the correction law and the heads still supply the logical information.
A stronger result must replace the heads themselves or avoid that
interface. Equation (1) only charges what is actually selected at a
dispatch boundary. It does not force a general simulator to materialize
the heads or to use this schedule. No unrestricted C-Wall 2 result,
Lean formalization or QEMU speed claim.

carrier: catalytic_tape
geometry: dirty reflections controlling successive S5 products
tape-native loop: borrow, route, correct, reflect, restore and compare
repro: python3 -B dirty_feedback.py --check
hardware dependency: none
