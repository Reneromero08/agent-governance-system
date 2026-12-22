# When a computation can act without returning its intermediate answers

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: shared_reversible_action
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error action_check.py --verify && python3 -B -W error action_audit.py
Research-Gate: diagnostic theory and negative transfer, three rounds complete, stopped

**3/3 · Exact construction, no C-Wall 2 crossing.** A sequence of
nonlinear reversible operations can run on one arbitrary bank without
reading a single logical wire between gates. We restored the bank
exactly. For this way of introducing the input, the minimum bank
width is governed by the number of independent responses across
contexts. Even unrestricted nonlinear encoders and readouts cannot
escape that count. Allowing repeated access to the input changes the
conclusion dramatically.

[Plan c7ac3efb8](ACTION.md) · [Checks](action_check.py) · [Independent audit](action_audit.py)
· [Receipt](action_receipt.json) · [Core candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_action.py).

The [preceding study](SUSPEND_RESULT.md) paid for parent information
at child queries. The AGS graph pointed to [Wall-3's group program](../../../../_refactor/handoffs/WALL3-20261222005600.md),
which kept the register small but paid for the traversal. We use its
commutator idea below as a counterexample to overgeneralization.
[Neon's nonlinear gate](../../../../_refactor/handoffs/NEON-20261222025311.md)
motivated separate readout and restoration faults. We test the whole
word rather than assuming a child XOR oracle. [Compass's context test](../../birth_of_a_compass/knowability_reports/selvedge.md)
motivated closing the response space under every next gate, since a
shallow agreement can disappear in a longer context. These are
design connections, not reuse of their measured scores.

## 1 · What does it mean to act without decoding?

Let x be the input. Use a single encoding operation Eₓ on an arbitrary
d-bit bank. For each public context c let R_c denote running a
reversible program and reading its terminal bit. Vector answers
contribute one context per bit. Require, for **every** initial state z,

    R_c(Eₓ z) XOR R_c(z) = f_c(x).

Run the public program on z, XOR its terminal observation into the
output, then reverse the program. Apply Eₓ, run the same program,
XOR the second observation, reverse and undo Eₓ. There is no saved
copy of the seed and no observation between gates. These are two
terminal observations, one final answer. The same input operation
is required for every c. The public program has no other access to x.
The input may be read again to undo Eₓ after the last observation.

### A bank-width bound independent of linear implementation

Choose any finite set of contexts. Put all R_c(z) in the vector R(z),
and all f_c(x) in F(x). For each x the set of attainable R values
is closed under XOR by F(x). Starting at one seed and composing input
operations therefore reaches a whole translate of the binary span of
the F(x). A d-bit bank has at most 2^d states. Consequently

    d ≥ rank over GF(2) of the matrix with rows F(x).

This proof does not require the encoders to commute or the bank
dynamics or readout to be linear. It does require the displayed
difference identity, a common encoder, and validity on every seed.
A separate input-dependent state or an input-dependent program breaks
the proof. This is a capacity bound, independent of program length.
It does not count the cost of realizing a rank-optimal encoding.

### A tight construction for nonlinear reversible words

On n wires take all single-target flips controlled by either one
or two other wires. The controls are positive. Give every nonempty
proper subset S one arbitrary borrowed bit. There are d=2^n−2 bits.
Eₓ toggles slot S by the product of its input bits. No feature vector
is allocated. Scan masks S and test whether x contains S.

For a gate whose target is t and control set C, apply to every
slot S containing t

    bank[S] XOR= bank[(S without t) union C].

No source contains t, so these updates commute within a gate and
the whole gate is self-inverse. On a feature vector this implements
the logical flip by distributivity and idempotence of Boolean variables.
On the arbitrary bank it is an invertible linear operation. Thus the
difference of two trajectories follows the logical computation even
though neither trajectory need be a valid feature vector. Read only
the singleton slots at each terminal. Reversing the gate order
restores everything.

To prove minimality start with singleton responses and prepend gates
to all currently generated functions. One gate can increase polynomial
degree by at most one. For any desired subset S of size at least two
and at most n−1, take two members a,b and a spare t outside S. Use the
already generated monomial on (S without a,b) union {t}. Its XOR with
its pullback through t XOR= ab is exactly the monomial on S. The
monomials are independent by triangular evaluation on subsets.
No empty or full term is introduced. This proves matching rank
2^n−2, including for arbitrary nonlinear implementations under the
same terminal contract. If only one terminal wire is exposed, three
single-control gates can swap any other wire into it.

For instance, on four wires set x₁ XOR= x₀x₃, then x₀ XOR= x₁x₂.
The final x₀ includes x₀x₂x₃. A representation keeping only linear
and quadratic terms can pass every one-gate test and fail here.

On three wires all 9 gates × 8 inputs × 64 seeds passed. Omitting
the final undo of Eₓ preserved every answer but damaged 4,032 banks.
Removing the nonlinear update to the singleton target broke 384
answers while allowing restoration.

## 2 · Composition separates two kinds of growth

| Wires | Linear controls only | Mixed ranks from depth zero to first stable layer | Minimum mixed bank |
|---:|---:|---|---:|
| 3 | 3 | 3, 6, 6 | 6 |
| 4 | 4 | 4, 10, 14, 14 | 14 |
| 5 | 5 | 5, 15, 25, 30, 30 | 30 |
| 6 | 6 | 6, 21, 41, 56, 62, 62 | 62 |
| 7 | 7 | 7, 28, 63, 98, 119, 126, 126 | 126 |

The checker closes actual Boolean truth columns by binary elimination.
The audit checks the separate subset count. Every adjacent three-wire
pair passed on every input and seed, 41,472 executions. The 192 fresh
checks on 3–8 wires doubled the stream length from one to 128, verified
the split action against the unsplit action on arbitrary state and
checked both final output and restoration. They also checked the
ordinary clean construction initialized to the input features.

For two actions of lengths L and L the bank for their concatenation
is still d. The program is supplied as an indexed flat word. This
saves no recursive generator stack unless that generator is available
in small space. The test compiles by streaming the subset rule.
It uses no hidden table of transformed gates. Each public gate costs
two n-bit masks, so the common program costs 2nL bits. If those masks
must be generated recursively, that cost must be added. Each run
scans 4Ld+2d masks, makes 4L(d/2) gate XORs and twice toggles every
nonempty proper submask of x during encoding and undo. All operations
are exact bits.

The packed reservation is d + 5n + bit_length(L) + 6, charging the
output accumulator, two gate masks, subset and source indices, counter
and control. Direct evolution holds n ordinary wire bits, two masks
and the same counter and flags. At n=8 and L=128 this is 308 versus
38 bits, plus a common 2,048-bit read-only program. The bank method
makes 65,024 feature XORs. Direct needs only 128 conditional flips.
A zero-initialized feature bank needs just one traversal and no undo.

**Total-space control.** If an algorithm works for every borrowed
string, ordinary memory can emulate it by choosing zero and using
the same number of total bits, with any initialization work charged.
Consequently a catalytic construction can produce a better ordinary
algorithm, or reduce the separately counted clean budget, but cannot
beat its own ordinary emulation on total capacity. A crossing would
need the resulting algorithm itself to beat the general exponent.
Fixed-width composition here is equally available to direct evolution.

## 3 · Does the result survive the unrestricted task?

### One bank for all sweeps

Use one indicator slot per (head, tape) configuration. Inject the
single slot (identity,x). Each local cell update permutes these slots
because the post-step head reveals the flip and the recovered input
bit identifies the inverse generator. For each of the two directions
compile the 240 local cases into cycles. Apply their pivot swaps on
every assignment of the untouched cells. Use the reverse swap schedule
to rewind. The terminal observation XORs the binary labels of occupied
slots. An indicator difference therefore returns the entire answer.

| Balanced width | Dirty bits alone | Swaps per answer including reversal | Seeded checks |
|---:|---:|---:|---:|
| 2 | 480 | 7,136 | 12 |
| 3 | 960 | 31,920 | 24 |
| 4 | 1,920 | 114,176 | 48 |

All answers and restorations passed. Each direction has 240 slots
and respectively 21 and 13 cycles. One cell update uses 2^(w−1)
copies of the corresponding local permutation. Also charge two
terminal scans of 120·2^w slots, two input toggles, the 480 compiled
local cases, cycle storage and indexing. A packed cycle list can
use 480 eight-bit labels with end markers, 240 visited bits during
construction, one temporary 240-entry local permutation and O(w+log T)
bits for indices, answer and control. The checker uses Python lists.
The bank column excludes those costs.

The exponential slot count is an upper bound for this implementation.
There is a separate lower bound for **this whole-answer interface**.
With a fixed start head, the complete S5 result is injective on w-bit
inputs. Its 2^w distinct answer vectors span at least w dimensions.
So even optimal compression in this interface costs at least w bank
bits at T=w². This does not constrain one fixed decision bit, or
arbitrary simulations allowed to keep consulting their input.

### A counterexample to extending the bound to all shared actions

OFF_MOONSHOT: scope proof. For the family of equality questions
indexed by n-bit patterns y, the response matrix is the identity.
One context-independent perturbation needs at least 2^n bits. Yet
**three arbitrary bits suffice if the input controls the program**.

Let Tᵢⱼ(a) add a times bank bit j to bit i over GF(2). For distinct
i,j,k, executing Tᵢₖ(a), Tₖⱼ(b), Tᵢₖ(a), Tₖⱼ(b) gives Tᵢⱼ(ab).
The audit verifies all six index orders, four controls and eight seeds.
Replace a and b recursively by conjunctions of bit matches. For n a
power of two this takes n² leaf operations per traversal. Toggling
bit j between the two restored trajectories and observing i returns
the conjunction. Undo the toggle. All three bits restore. A base-four
path counter and wire labels generate the schedule in O(log n)
control space by retracing the path from the root. Charge four
traversals, repeated input tests and O(log n) path decoding per leaf.
Ordinary equality still wins with one scan. This is why the rank
theorem must stay attached to its input-access assumption.

### Repeated injection on the unrestricted core

The [new candidate](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_action.py)
uses one 240-bit bank throughout execution. At each cell, index the
current head and incoming tape bit. The eight masks for that direction
are the output bits of the local permutation across all indices.
Observe their parities, toggle the indexed bank bit, then XOR in the
new parities. The resulting eight bits give the next head and write.
The bank remains changed across cells. Seal the answer and walk the
tape backwards by the inverse table, undoing each toggle. No history
log or seed copy. This variant explicitly reintroduces a live row
and local decoding. It is the scope challenge, not the whole-word test.

All 510 inputs at widths 1–8 and 20 fresh cases matched the oracle,
the direct baseline and compiled column lookup. Each used zero,
all-one and fresh banks, for 1,590 exact restorations. A corrupted
first readout failed the inverse source check in all 530 cases.
Skipping the last repair preserved all 530 answers and damaged all
530 banks. The immutable harness pruned the scaling.

| Width | Direct bits including control | Repeated injection, cold bits |
|---:|---:|---:|
| 8 | 64 | 8,528 |
| 16 | 78 | 8,542 |
| 32 | 100 | 8,564 |
| 64 | 138 | 8,602 |
| 128 | 208 | 8,672 |

Each invocation builds 480 transitions, 3,840 mask positions and
480 inverse entries. The two tables cost 7,680 bits. Add w tape
bits, 6·bit_length(w)+96 control and scalar scratch, the 240-bit
bank and two wide temporaries. Width 128 still costs 992 mutable
bits if both tables are supplied read-only. There are 16w² masked
parities of 240 bits, 2w² bank toggles, w² inverse lookups and two
reads per source bit including verification. The sealed output is
common. Direct uses w² cell steps. A compiled direct lookup needs
only 480 eight-bit columns and w² indexed reads. The bare direct
meter is w+7. No timings or hardware speedup inferred.

**Stop.** The transferable result is a test of an architecture. Ask
which transformations must share the same input encoding, count
their independent terminal responses, then expose the cost of
any later input access. The bank can remove intermediate decoding
and still be too large. Repeated input access can avoid that bound
and still cost too much work or live state. No further tuning of
this representation is warranted. Both walls remain open.

Run the two REPRO commands beside this report. From moonshot_core
run `python3 -B -W error core_wall2_harness.py candidates/cand_s5_action.py`.

OFF-FRAME for a complexity crossing.
