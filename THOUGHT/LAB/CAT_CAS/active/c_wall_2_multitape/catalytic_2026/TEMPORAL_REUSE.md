# Can time turn a borrowed bank into more workspace?

FRAME: bridge
CARRIER: catalytic_tape
REPRO: python3 -B temporal_reuse.py --check
MOONSHOT_BRANCH: temporal_reuse
CORE_TARGET: C-Wall 2, balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: two diagnostic communication families accompany an unrestricted core test
Research-Gate: diagnostic theory and one transfer, no tuning or promotion

## Frozen scope

Test whether repeated modifications to one arbitrary bank let a uniform
deterministic simulator use O(T^(1/2-epsilon)) **total** work bits for some
fixed positive epsilon. T counts original steps. No limit on simulator
rereads, no external schedule or answer tables. Charge addresses, work
heads, adaptive choices, phase, nested continuations, input movement,
output staging and restoration. Require the requested answer and exact
return for every input and seed. Compare with directly carrying ordinary
bits, including the strategy of running a valid program with seed zero.
Source time and simulator time may differ.

One attempt per mechanism. First derive a capacity and a counterexample
for an additive update over repeated visits. Then allow controlled shears
between dirty coordinates and test the same obstruction. Finally try
temporal composition on the complete immutable balanced S5 oracle. Stop
on a surviving linear term, any bad return, or a direct match even if the
communication examples are positive. No inference from a fitted exponent
alone. No follow-up parameter search.

Census: paired inner products (d, rounds) = (1,1), (1,2), (1,3), (2,1),
(2,2), and equality at n=1,2,4 on all eight three-bit tapes. Check loss
of the closing change and removal of the shear. Fresh checks: inner
products at (3,3) and 8- and 13-bit equalities, all seeds on deterministic
matched and mismatched inputs. Full S5 and every one-bit seed through
width 8, additional widths 11,17,33 and immutable widths 8 through 128.
Use the [previous bridge](TENSOR_WORKSPACE.md), [prior clock argument](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md)
and [single-action limit](../../riemann_holtz_2612/observer_minimum/ACTION_RESULT.md).

## Verdict

**Temporal reuse works. The tested mechanisms do not give a general
sub-square-root simulation.** One bit can participate in arbitrarily
many independent cross-input products. Three bits with controlled
interactions escape an exponential visit requirement that applies to
commuting updates. Both examples have ordinary small-space algorithms.
On the full evolving S5 tape the working row survived, costing sqrt(T)
on its own. These are different claims.

[Construction and census](temporal_reuse.py) · [Receipt](temporal_reuse.json)
· [Independent algebra checks](temporal_audit.py) · [Core candidate](../moonshot_core/candidates/cand_s5_temporal.py)
· [Immutable harness](../moonshot_core/core_wall2_harness.py).

This follows [KBQA-20261224082251](../../../../_refactor/handoffs/KBQA-20261224082251.md).
The AGS graph returned that handoff and the [joint consistency check](PHASE_CANCELLATION.md).
The earlier bridge charged fresh wires on every visit. Here the question
is whether repeated operations on the **same physical bits** buy independent
interactions, and whether the schedule fits. All ranks below are binary.

## 1. A limit even with no time bound

Let Alice hold x and Bob hold y, independent n-bit strings. One visits
at a time. Count every bit of physical work state, with d in the bank
and at most 2^c configurations outside, including the verdict accumulator,
program counter, work and input head positions, retained query information,
private state, clocks and any feedback. For fixed tape count and alphabets,
input addresses add O(log n), work addresses O(log(S+2)) to S bits of
storage. Output is write-only apart from charged state. No outside clock.
The competing ordinary machine can always initialize d writable cells
to zero and run the same procedure. This [existing observation](../../riemann_holtz_2612/observer_minimum/BORROWED_POINT_RESULT.md)
preserves worst-case space and permits arbitrary control. It says nothing
about whether the schedule itself is a better algorithm.

### What a repeated visit can cost

Use a fixed alternating order of potential slots. In each slot the
owner may compute arbitrarily on its input, reread it, use its own
history determined by that input and the slot index, apply a bank map,
and XOR any local Boolean function of its input and the incoming bank
into the answer. Fold any local sequence into that map and function.
Neither the accumulated answer nor a hidden cross-party register may
select future maps. Allow either party to end the protocol by a local
decision determined by its input and slot. Active-slot indicators
therefore factor as a(x)b(y), even for input-dependent lengths. Assume
the bank maps of opposite parties commute for each pair of inputs and
slots. Maps on the same side need not commute. Missing local maps can
be defined as identities outside local live prefixes.

**Claim.** For a correct deterministic execution with all seeds restored,
the answer matrix has rank at most 2^(c+d), regardless of the allowed
number of rereads, in this model.

*Clock.* For fixed x,y the sum of actual visits over the 2^d seeds
is at most 2^(c+d). A complete configuration cannot repeat within one
halting run. Runs with distinct seeds cannot merge at different times
either, since the remaining computation would return the same bank.
This is the [suspension argument](../../riemann_holtz_2612/observer_minimum/SUSPEND_RESULT.md#replay-cannot-be-an-invisible-clock).
Count real event boundaries in the implementation. Any external
interpreter phase needed to distinguish them is state. Here the number
of visits is seed independent, so the maximum L over inputs is at most
2^c. For seed-dependent running times this step gives only a mean on
each input. Never charge an exponentially long instruction stream as
a unit operation or count skipped slots as executed.

*Rank.* Fix seed zero for the answer calculation. At any active Alice
slot, reorder the earlier bank maps so Bob's act first. The intermediate
value is some b_t(y) in a set of size 2^d. Alice's contribution is
therefore h_t(x,b_t(y)), a matrix with at most 2^d distinct columns.
Multiplying by the active-slot indicator scales rows and columns and
cannot increase rank. Bob's slots give the transposed argument.
This proof uses actual consecutive visits, with termination truncating
a prefix. Pad unexecuted suffix contributions by zero. Summing the L
matrices over GF(2) gives rank at most L times 2^d. Start the answer
at zero and count its final local update as a visit. This proves the claim.

**Decisive test.** Equality on n-bit strings has the identity matrix,
of rank 2^n. Thus c+d ≥ n. A deterministic source machine solves equality
in T=Θ(n) steps by copying x, rewinding and comparing y on a work tape.
Consequently this whole restricted strategy cannot simulate every such
source in sub-square-root total space, even with unrestricted rereads.
Its failure is asymptotic and independent of the input layout cost.
Private histories are allowed here only when they do not carry hidden
cross-party feedback. An adaptive machine that changes its next
operation based on a mixed register is outside this claim.

### What remains valid with arbitrary adaptive control

For a general one-head deterministic simulator, at a fixed physical
input cut alternate left and right maximal visits as in the previous
bridge. Absorb both possible verdicts with the final seed into explicit
halt states. Include nonexit as a sink in the local tables. Pad to a
finite common maximum for the given length, which exists by total
halting on finitely many inputs and seeds. A table maps incoming
configurations to outgoing ones using only that side's input, including
any adaptive decisions. Set W to the complete alphabet size including
padding states and all control.

If the sequence of these **full** maps admits a common partition into
p consecutive intervals such that all opposite-side maps commute
within each interval, each interval can be reordered left then right.
Use one state wire between these two groups and one between consecutive
intervals. The initial seed is on the left and the final seed is checked
on the right. Cutting the resulting 2p visits gives

    log₂ rank(answer) + d ≤ (2p−1) log₂ W.

Indeed the acceptance tensor is answer times the seed identity.
Each assignment of wire labels contributes a rectangle. Alternatively
one may exhibit a factorization of each interval into these two local
maps directly. Include the absorbing tags when proving it. The
partition must be independent of the inputs. If only singleton
intervals work, the result gives no useful compression. Thus this is
a necessary test on genuine adaptive executions, not a claim that their
maps generally commute. The earlier cumulative traffic bound also
continues to apply without any commutation premise.

## 2. Exact capacity of simple shifts

Now restrict each visit to a local XOR displacement and an affine
readout of the incoming bank. First take k+1 pairs of alternating
visits, publicly scheduled, hence 2k+1 inter-owner crossings. For
a Boolean function f define its mixed part by

    M(x,y) = f(x,y) XOR f(x,0) XOR f(0,y) XOR f(0,0).

The exact capacity in mixed rank is **2kd**. To see the upper bound,
write each pre-visit bank as seed XOR cumulative Alice displacement X
XOR cumulative Bob displacement Y. Only a local slope dotted with the
other side's displacement survives taking the mixed part. Alice's
first visit has no Bob displacement. At Bob's last visit the sum of
all Alice displacements must be constant, since it equals the sum of all
Bob displacements for every independent input pair by exact return.
Thus at most 2k terms each have rank d or less. This sharper bound
uses the fixed schedule. It does not assume the local slopes are linear
in the input.

For equality the nonzero-index submatrix of M is I+J of odd order
2^n−1. Its only null direction is the all-ones vector, so its rank
is 2^n−2. At n=13 a three-bit additive bank needs at least 1,365
visit pairs **beyond the first**, or 2,731 crossings. This is just the
affine bound. The nonlinear local-readout bound in section 1 is
separate.

### Construction attaining 2kd

Alice owns d-bit pairs (x_i,u_i), Bob owns (y_i,v_i) for 0 ≤ i < k.
The desired parity is the XOR of x_i·v_i and u_i·y_i over all i.
The mixed rank is 2kd by the unit-vector submatrix and the displayed
factorization. The answer bit starts at zero. Let z denote the unknown
initial bank, never saved.

- At A₀ accumulate every u_i dotted with the bank, then XOR x₀ into it.
- At B_i clear y_(i−1) by XOR if i>0. If i<k accumulate v_i dotted with
  the bank and XOR y_i into it. At B_k accumulate every v_i dotted with
  the bank after clearing.
- At A_i for i>0 clear x_(i−1), accumulate u_(i−1) dotted with the bank,
  then add x_i by XOR if i<k. Execute A₀,B₀,A₁,B₁,…,A_k,B_k.

At the interior readouts the bank is z XOR y_(i−1) or z XOR x_i.
Endpoint readouts cancel every z term. Each displacement is undone
once. No copy, guessed seed, observation log or reset is needed.
Even a **single dirty bit** carries arbitrarily many such interactions
over time.

For this schedule the exact logical costs are 2k+2 visits, 2k+1
crossings, 4k d-bit XOR displacements and 4k d-bit dot products.
That is 8kd local input-bit reads including 4kd rereads. Implement
bitwise with d dirty bits, a parity bit, constant bit scratch and
O(log(kd+2)) charged control/addresses. On a single head scanning
two consecutive input blocks, travel can cost O(k²d) moves plus
counter and bank access work. For fixed d=1 this is logarithmic space
for a linear-time source problem. A direct two-way schedule carries
one d-bit word per crossing, using 2k crossings and one running
parity. Send x_i, compute its product on Bob's side, return y_i and
compute the other product on Alice's side. Add a final crossing if
the output belongs on the right. It reads each of 4kd bits once.
The temporal capacity is real and gives no total-space win here.

## 3. A counterexample once the updates interact

Let E_ij(a) toggle dirty coordinate i by a times dirty coordinate j
over GF(2). For distinct i,j,l the four operations

    E_il(a), E_lj(b), E_il(a), E_lj(b)

equal E_ij(ab). Coordinate l returns, j stays fixed and the two
occurrences of the old l in coordinate i cancel. The cross-party
operations need not commute. This is a linear shear on the dirty
register for a fixed input. Its dependence on the control data creates
the product. Calling it arbitrary nonlinear computation on the bank
would overstate the test.

For equality of n-bit inputs, pad to P=next power of two using public
zeroes. At each leaf Alice applies E_ij(1 XOR x_i') and Bob applies
E_ij(y_i') for the selected input position i'. Together these implement
a shear controlled by equality at that position. Recursing on the
four-operation identity gives M=E_01([x=y]) on exactly three dirty
bits. Toggle bit 1, apply M, toggle bit 1, apply M. This flips bit 0
by the answer for every seed, restoring the other two. XOR observations
of bit 0 before and after this sequence into the output bit, then repeat
the sequence to restore bit 0. No full seed is stored.

The fixed stream has P² leaf pairs per M and four uses of M, so at
most 8P² local input-bit reads, 8P² controlled shears, four constant
toggles and two output taps. Ignoring padded zeroes, each real bit on
each side is read 4P times, giving 8nP real reads and 8nP−2n rereads.
Generate the next leaf directly from the base-four instruction index.
The counter is 2 log₂ P bits, position log₂ P bits, with loop indices,
register selectors, heads and control fitting O(log(n+2)) additional
bits. No materialized word or hidden recursion stack. A bitwise
implementation has polynomial time, for example O(P²(n+log²(P+1)))
on a single input head including travel. With two contiguous inputs
that head can spend cubic time. The Python integers are read-only input
representations, not constant-time physical shifts in this accounting.

At n=13, P=16. There are 1,024 leaf pairs and 2,047 inter-owner
crossings, below the additive lower bound of 2,731. Attach the constant
toggles and taps to the adjacent visit. The stronger result is asymptotic.
Three interacting bits reduce exponentially many mandatory visits in the
commuting model to polynomially many in this construction. Simple direct
comparison by index also uses O(log n) space and at most quadratic input
travel. The commuting limitation is not a general machine lower bound.

### What if the entire answer is a word of shears?

For a binary formula over AND and XOR, use the four-operation rule for
AND and concatenate matching shears for XOR. At depth h the unrolled
word has at most 4^h leaves. With an efficient uniform path generator,
a depth-first traversal uses O(h) path and selector bits plus generator
space, three dirty bits and constant output state. Ordinary depth-first
evaluation also takes O(h) bits plus the same navigation cost. This is
a sufficient condition when both costs are genuinely sub-square-root.

A literal no-row compilation of the full balanced computation fails
the clock test. For example expand each of the seven next-head bits
as an XOR of its satisfying eight-literal minterms on the seven old
head bits and the symbol. Give unused head codes output zero. Each
head bit is nonconstant because fixed-symbol multiplication permutes
120 states. In any one minterm, a balanced eight-way AND uses each
literal eight times under the four-operation rule. Choose one old
head-bit literal through all T updates. Even that one lineage has at
least 8^T leaf executions in the unpruned word. A seed-independent
literal traversal therefore needs at least 3T bits of non-dirty
configuration capacity at leaf events, including any address in an
external instruction stream. This is an analytic failure of this
compiler. No such large word was run. Simplifying, sharing or replacing
the word changes the argument.

## 4. Full S5 transfer and costs

The executable transfer tests how much of a transition can be fused
before paying the row cost. For fixed incoming head and direction,
pack the next head and two output symbols as the nine-bit F(x,y).
Evaluate all four symbol cases from the public transition law on demand.
Let C=F(0,0) and let Δ be the XOR of all four values. Use

    F(x,y) = C XOR x(C XOR F(1,0)) XOR y(C XOR F(0,1)) XOR xyΔ.

The mixed update uses y·z and y·(z XOR x) with the **same** dirty bit,
then undoes the x displacement before writing the pair. Both y reads
and both x toggles are actual accesses. The schedule never caches the
two source bits as a pair. The input-dependent head chooses the next
coefficients, so the commuting-model lower bound does not apply to the
whole solver. Induct on pairs, sweeping in the mandated direction.
An odd tail uses one ordinary update. This proves the full output and
exact return for any width, sweep count and seed, including rejection
of a claim based only on output agreement.

For width w and t>0 let B=t floor(w/2) and U=t(w mod 2). The transfer
performs 8B+U elementary S5 transitions, 6B+U source-bit accesses,
2B dirty toggles, 2B mixed tests, and wt row writes. The first sweep
reads the immutable input 6 floor(w/2)+(w mod 2) times, including
4 floor(w/2) rereads. Later sweeps use the live row. Each pair visits
only its two adjacent symbols, so travel is O(wt), with extra moves
for backtracking. Counter maintenance can add a logarithmic factor.
No learned coefficients, compiled answer table or uncharged history.
The common fixed S5 transition table can equivalently be implemented
in finite control. The direct evaluator does wt transitions, wt source
reads and wt writes.

The register reservation includes w row bits, six index/counter fields
of bit_length(max(w,t)) each, 8 control bits, 7 head bits and 16 local
scratch bits. Temporal composition adds five nine-bit words for corner
values, mixed difference and output, and one dirty bit. These are upper
budgets, not minimum circuits. The row itself gives a matching linear
obstruction for these implementations. Final sequential output is
write-only and charged w+7 output bits in both cases. Python materializes
the returned tuple for the harness. If it must remain in writable
memory alongside the row, add w+7 to both. The independent core direct
meter reports only row and head, so use the matched column to compare.

| w=t | T | Core row+head | Matched direct | Temporal total | Dirty | Temporal transitions |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 15 | 63 | 109 | 1 | 256 |
| 16 | 256 | 23 | 77 | 123 | 1 | 1,024 |
| 32 | 1,024 | 39 | 99 | 145 | 1 | 4,096 |
| 64 | 4,096 | 71 | 137 | 183 | 1 | 16,384 |
| 128 | 16,384 | 135 | 207 | 253 | 1 | 65,536 |

At 128 the temporal 253 bits consist of 252 non-dirty and one borrowed.
The two matched marginal increases per extra width bit were both 1.0938.
The temporal exponent fit of 0.2008 is an artifact of fixed overhead.
Its raw ratio is 1.9766 and the implementation explicitly allocates
sqrt(T) row bits. The immutable harness pruned the candidate. In the
receipt run CPython traced 3,176 peak bytes at 128 versus 3,168 for
matched direct. These process-specific allocations include host objects
and exclude preexisting tables. They are printed separately on replay.
No hardware claim or timing advantage.

## 5. Checks and decision

Run here with Python 3 and the standard library.

    python3 -B -W error temporal_reuse.py --check
    python3 -B -W error temporal_audit.py
    python3 -B ../moonshot_core/core_wall2_harness.py ../moonshot_core/candidates/cand_s5_temporal.py

- 272,160 product cases were exact, including every starting bank for
  each tested input. Omitting the final y removal broke 201,944 returns.
- 3,744 equality cases were exact. Omitting the second translation
  broke 696 returns. Replacing shears by commuting translations lost
  696 answers. The two mutations separate answer and restoration.
- 1,212 complete S5 runs with both seeds matched. Omitting the second
  mixed term lost 1,190 results, including 329 illegal heads. The
  first sham replay stopped on such a head. The recorded replay counts
  this as a failure before indexing the transition table. Valid runs
  use the unchanged arithmetic. At width one there is no pair to break.
- The independent audit uses tuple-valued transitions and enumerates
  all 1,920 head, direction, pair and seed combinations. 236 of 240
  head/direction choices have a nonzero mixed term. All 192 local shear
  identities passed. Source hashes bind the receipt to both the solver
  and unchanged core. Neither the algebra nor the numerical checks
  constitute a Lean formalization.
- The initial runner imported the local candidate as a module, which
  failed the frontier import check. The replay uses the standard library
  to run the same AST-checked script. The [replay binding](temporal_replay.json)
  preserves the original receipt hash and pins both runner versions.
  Every scientific field, candidate hash and core hash reproduced.

**Stop.** Prune this route to a general total-space saving. Reusing the
same dirty bit transfers genuinely new products each time, and changing
the interaction rule escapes the commuting bound. The remaining cost
is generating and navigating the evolving computation. A next proposal
would have to reduce that cost on the unrestricted problem and survive
the ordinary same-schedule control. More small equality or paired-gate
panels cannot establish this. C-Wall 2 remains open.

carrier: catalytic_tape
geometry: commuting input actions and controlled shears over time
tape-native loop: borrow, displace, accumulate, restore, verify full endpoints
repro: python3 -B temporal_reuse.py --check
hardware dependency: none
