# A restored tape can select a test. Who supplies the distribution?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: borrowed_evaluation_point
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: the one-bit comparison diagnoses rereads. The full harness decides the candidate.
REPRO: python3 -B -W error borrowed_point_check.py --verify && python3 -B -W error borrowed_point_audit.py
Research-Gate: diagnostic proof and exact census, stopped without optimization

**The answer and restoration can be unconditional while the saving is
distributional.** In this example, a uniform independent starting tape
guarantees few expected late reads on every fixed unequal pair. Every
fixed tape admits an unequal pair that forces the entire fallback.
The full balanced computation still uses linear width. C-Wall 2 stays open.

[Plan](BORROWED_POINT.md) · [Candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_borrowed_point.py)
· [Census](borrowed_point_check.py) · [Independent audit](borrowed_point_audit.py)
· [Receipt](borrowed_point_receipt.json). Run REPRO beside this file. Hardware dependency: none.

## 1. Which benefit survives?

Fix the input and a deterministic program. An arbitrary tape includes a
point mass on any one string. No deterministic function of that tape can
guarantee a fresh unbiased coin for every such distribution. For a cost
C(x,d), requiring the bound for every distribution of d is equivalent to
requiring it for the worst d. An average over d for each fixed x puts
the quantifiers in a different order. Even an initially uniform tape is
not fresh for later questions chosen using information about the tape.

Two consequences for total space and for the paper:

* For a pure deterministic machine correct on every starting tape, fix
  the tape to zero and provide that many ordinary writable bits. Simulate
  each transition. At most the same clean plus borrowed work space is
  needed (plus normal addressing where applicable). This preserves a
  worst-case bound. It does not simulate an expected-time guarantee by
  picking a universally good point or rule out savings in clean space.
* In an exact online dictionary, suppose extra borrowed cells reset after
  EACH operation for every initialization. Fix them to zero. Within each
  operation a cell-probe decision tree can remember simulated writes to
  those cells in its path, for free. Nothing passes through them to the next
  operation. Thus the ordinary deterministic structure has no more paid
  probes. The [dynamic dictionary bound, §§1–2](https://arxiv.org/html/2612.15100v1)
  still applies for N keys, N squared universe and O(N) persistent words
  of the specified length. For reset only at the end, count all persistent
  cells and recheck the space hypothesis. This argument does not give
  free local storage on a Turing machine.

The Lab's [horizon](../../c_wall_2_multitape/catalytic_2026/RESEARCH_HORIZON_2026.md)
points to [compress or compute and CBPL = CL](https://eccc.weizmann.ac.il/report/2024/106/).
That result concerns deterministic simulation with a catalytic space budget.
It supplies neither fresh coins nor a bound below sqrt(T) on total workspace.
The AGS graph returned [Wave 65](../../../../_refactor/handoffs/NEON-20261223193130.md).
Its distribution of phase tapes and tolerance test differ from exact restoration
on every discrete seed. No inference from its neural accuracy is needed here.

## 2. Late comparison, with all tapes and both answers covered

Consider a width w balanced S5 input x followed later by a reference y.
Ask if their complete endpoints (head AND tape) agree. Each local step
is invertible: the new head determines the nonlinear flip, then the recovered
input bit selects the group multiplier to undo. Hence comparing x and y
directly avoids both simulations. The observer
is deliberately weaker than returning an endpoint.

Read x before y arrives. After that cut, count each additional read of one
bit of x. Allow arbitrary computation and y access. Use k borrowed bits as
a point d. In base 2^k, right-align the digits of x, with leading digit first.
Evaluate the resulting polynomial at d modulo a prime p just above 2^k.
Keep d in clean storage and use the borrowed bits plus one carry for the
residue. Evaluate y at the same point, restoring the borrowed tape from d.
Distinct residues certify inequality. On a tie compare the first w-k bits
exactly. Equal prefixes and equal residues force the last digit to agree
because its coefficient is one and the digit is smaller than p.
No probabilistic answers. No copy of x at the cut.

For unequal inputs, the nonzero difference polynomial has at most
floor((w-1)/k) roots. With independent uniform d the expected number
of late x reads is at most

    (w-k) floor((w-1)/k) / 2^k.

With k = ceil(2 log2 w) for large w this is O(1/log w). The candidate
rounds k up to twice ceil(log2 w), with a smaller exhaustive width-eight
fixture. For 2k <= w every point has a bad pair: up to leading zeros the
digits (1,0) and (0,d) have the same residue. Equal inputs always take
the fallback. The expectation only concerns distinct inputs. A direct
clean implementation with a supplied uniform point has the same behavior.

| Width 8, k = 3, p = 11 | Result |
|---|---:|
| All ordered inputs and all tapes, correct and restored | 524,288 / 524,288 |
| Wrong if the exact check is removed | 47,974 |
| Unequal pairs with zero / one / two bad points | 29,238 / 24,110 / 11,932 |
| Worst over unequal pairs of mean late x reads over tapes | 1.25 |
| Worst over pairs and tapes | 5 |
| Mean over uniform unequal pairs and tapes | 0.45931 |
| Direct first-four-bit cache, same data-dependent clean cut bits, uniform unequal pairs | 0.10196 |
| Direct first-seven-bit cache, same total cut bits entirely clean, uniform unequal pairs | 0.00392 |

The two direct controls stop on mismatch. Their worst late costs are four
and one bits respectively. Their uniform-pair means are 6656/65280 and
256/65280. Uniform pairs favor direct early exits. A concentrated workload
of long common prefixes can defeat that advantage. A nonrandom point
with no dirty tape can duplicate any single row of the seed results.

Cost details: x and y each cost w initial bit reads and each costs w-k
more on a tie. Each fold performs ceil(w/k) modular multiply-adds, with
two folds per comparison. Trial division to find p is charged once per
call, O(2^(3k/2)) trial divisions as a loose bound (Bertrand, then up to O(2^(k/2)) tests per candidate), O(k) scratch bits.
At the cut, with width, modulus and position fixed, data state is k+1
clean plus k dirty bits. During the calculation the point, two residues,
current digit, product, quotient/remainder scratch and indices together
cost O(k + log w) bits. There is a load and clear, two low-word updates
per digit position across both folds, a clear between folds and a final
restore. Reference answers, truth tables and bank comparisons are external
verification. These are bit-probe and workspace results, no elapsed-time win.

## 3. Why changing the point adaptively cannot rescue this guarantee

Here is a cut bound for arbitrary encoders, strengthening the no-reread
case for this specific observer. Include every input-dependent head,
program state, stack, cache and pending output in c clean bits and b dirty
bits. No other history is visible. There is no answer before y arrives.
For exact equality and exact restoration of all b bits, suppose at most
r late x-bit probes are used on **every unequal pair**, with even unlimited
probes on equals. Then

    2^c sum_{i=0}^r binom(w,i) >= 2^w.

Proof. Group all (x,d) by their cut configuration. In one group x uniquely
determines d, since equal x and identical continuation cannot restore two
different tapes. For a member x give y=x and follow its accepting run for
at most r source probes. Those replies isolate x in the group. Another
member matching them would either accept incorrectly or need more than
r probes on an unequal input. This holds for adaptive addresses. Multiply
the corresponding bit literals, collapsing repeats. On the group this
multilinear polynomial of degree at most r is the indicator of that member.
All such indicators are independent. There are only sum binom(w,i)
monomials through degree r. Multiply this dimension by at most 2^(b+c)
groups and compare with 2^(b+w) input-tape pairs. The b bits cancel.

Thus for c=o(w), r must reach at least (1/2-o(1))w by the binomial tail
bound. This includes any deterministic reshaping of d using x. The same
argument for a fixed d counts c+b live bits. When total space is o(w),
every individual seed therefore has a hard unequal pair. For an independent
distribution with heaviest atom m that pair costs at least
m(1/2-o(1))w in expectation. The cheap guarantee needs genuine dispersion.
This is a necessity bound, not a sufficient condition on min-entropy.
The independent audit counts isolable members of every nonempty width-three
group. The proof handles arbitrary widths.

## 4. Returning the real endpoint

The candidate recomputes the prefix residue with w-k rereads and subtracts
its product with d from the saved residue to recover the last digit. It
restores d and runs the actual w sweeps. It uses 2w-k source reads,
2 ceil(w/k)-1 fold steps, one modular subtraction of a product and w^2
local S5 updates. Direct simulation needs only w initial reads and the
same updates. A plain final-digit cache can also attain w-k late reads.

| Width | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|
| Candidate charged bits | 91 | 160 | 204 | 264 | 356 |
| Stock direct meter | 15 | 23 | 39 | 71 | 135 |

The candidate reserves w tape bits, k borrowed, ten (k+1)-bit arithmetic
slots including double-width temporaries, six counters of bitlength(w)
at t=w, and 16 bits for head and flags. These are logical upper budgets,
not Python heap measurements. The stock direct meter counts w+7 only.
Even granting both the same counter and control allowance, both materialize
w cells. The verdict follows from that linear term alone. The unmodified
[harness](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
reported PRUNED_NO_SUB_SQRT_SCALING with marginal 1.4375.
The census also checked all 2,048 full width-eight endpoint/tape cases.

At a fixed cut before any output, exact full reconstruction has the sharper
constraint c+r >= w: within each configuration a binary tree of depth r
must distinguish all (x,d) because the output recovers x and the restored
tape recovers d. This does **not** add probes to space. A simulator can
spend many probes while using little memory. Neither cut argument covers
unrestricted interleaving, early output or general multitape simulation.
The seed shortcut stops here. No C-Wall 2 crossing or general impossibility.
