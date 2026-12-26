# What does exact restoration buy after two crossings?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_ports
CORE_TARGET: general deterministic multitape simulation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: capacity theorem and adversarial checks, no simulation candidate
Research-Gate: diagnostic parity of the return side, no empirical optimization
REPRO: python3 -B -W error global_ports.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [CatOS 4.43](../../../../_refactor/handoffs/CATOS-20261225235722.md)
· [Workspace model](TENSOR_WORKSPACE.md) · [Shift construction](TEMPORAL_REUSE.md)
· [Distinct paths](GLOBAL_FLOW.md). The new board question changes the
priority here. Can an arbitrary nonlinear deterministic computation use
the full wire rank after returning the dirty state to the original side?

Predict that r positive even crossings save **two** log₂ D terms
from r log₂ W, counting every initial tape, whereas odd r can save
only one in the leading dirty coefficient. W is the complete port
alphabet and D is the number of seeds. Try to refute this by changing
the seed label at every crossing, varying the last fanout with the
earlier transcript, unevenly splitting the final port and stopping
early as a function of the seed. Include the clock, addresses, visits,
all rereads and exact restoration. Separate the fixed schedule from
real machines with no supplied clock. Require a consequence when
the simulator's time is unrestricted and report its limits.

One mathematical test. Compare the previous cut, the clean schedule,
and direct computation. Check complete shift tables at (r,d) = (3,1),
(3,2), (4,2), (5,1), (6,1), with (7,1), (8,1), (3,3) reserved.
Check a four-crossing adaptive equality protocol, unequal last
fibres, a constant row, and erasure of the bank. Verify the rank
and weighted transcript inequalities from the actual tables.
Use the immutable S5 oracle at all even widths 4 to 16, compare
the complete bit-zero matrices with the prior receipt, and reserve
the terminal head sign at 14 and 16 as new observables. Stop after
these cases. A rank or visit bound alone cannot close C-Wall 2.

## Result

The parity of the side that **returns the seed** changes the answer.
For every field and every positive **exact** crossing count r,

    rank A ≤ (W₁ ⋯ Wᵣ) / D^e,       e = 1 for odd r, 2 for even r.   (P)

Here A is the indicator matrix of the requested bit, each Wᵢ is the
number of possible complete messages at crossing i, and D=2^d. Thus
with W=2^(c+d), log₂ rank A ≤ rc + (r−e)d. For example the first
five dirty coefficients are 0, 0, 2, 2, 4. This includes nonlinear
and irreversible local operations. It does not assume linear readouts,
commuting updates, fixed local running times or uniformly sized fibres.

The even case extends the two-message [CatOS theorem](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_theorems.lean)
to arbitrarily many returns. The odd case is the earlier identity cut.
The existing [paired shift construction](TEMPORAL_REUSE.md#construction-attaining-2kd)
already makes **both** leading dirty exponents sharp for fixed r
over the reals. Its two directions matter even at r=3. The new step
is to weight each *whole middle transcript* by the number of possible
last replies and apply independence separately at each first letter.
No general sub-square-root simulator or impossibility follows.

## 1 · The protocol and the counted variables

Alice has x, Bob has y. All pairs are legal and the two input sets
are finite and nonempty. The deterministic calculation starts with
Alice and seed z. At each crossing the complete mutable state moves.
The next visit is a function only of its input, the incoming letter
and, even if we grant it, the visit number. Include the addresses,
head positions, latent control, output latches and all saved work in
the letter. There is no separately retained observer, transcript,
clock or private state. Each visit may spend arbitrary time on its
own read-only input. At termination, the current side must output
the requested bit A(x,y) and return z for **every** x,y,z. Either
verdict is subject to both requirements. This is the port model of
[TENSOR_WORKSPACE](TENSOR_WORKSPACE.md#machine-and-accounting).
A clock available to a real machine costs space even if public rounds
are granted to a mathematical protocol.

For odd r the acceptance matrix on (x,z) versus (y,z') is
A tensor I_D. Each full transcript contributes a rectangle by local
compatibility with its letters, accepting verdict and returned label.
There is exactly one contributing transcript on a one-entry, including
over fields of positive characteristic. Rank is D times rank A, so
the rectangle count proves (P). For even r both labels are on Alice's
side. Simply flattening that same identity no longer pays.

## 2 · Even r, including r=2

Choose independent rows R of A over the field. For each x in R the
first letters i(x,z) are distinct over z, since a collision followed
by a common y could not restore two seeds. Let J(x,z) be the set of
all possible last letters as y ranges freely. For fixed x these sets
are disjoint between seeds, since Alice decodes the seed from x and
the last letter. Consequently with h(x,z)=|J(x,z)|,

    h ≥ 1,    Σ_z h(x,z) ≤ Wᵣ,    Σ_z 1/h(x,z) ≥ D²/Wᵣ.

The last step is ordinary Cauchy–Schwarz on positive integers.
All weights are rational counts outside the field.

**Fix a first letter i.** Each x that uses it does so from just one
seed z. Those rows remain independent. For each middle transcript
t=(m₂,…,mᵣ₋₁), group y by the following Bob-only test. Given i and
the preceding Alice letters specified by t, Bob must send exactly
the earlier replies in t. His last reply is v. Keep one column
function on Y for each nonempty set of y passing this test with
last reply v. Write b(t) for their number. Skip empty groups.
For r=2 the middle transcript is empty. For partial machines ignore
undefined local visits on impossible inputs. A spliced real prefix
always has a defined continuation.

A row x is the sum of these functions for transcripts consistent
with Alice's visits and for final letters she accepts. Indeed each
actual y follows just one sequence. Crucially, **if Alice's earlier
visits agree with t, every Bob-compatible v in this group belongs
to J(x,z)**. Splice its witnessing y to x starting at z. The visits
reproduce that prefix one message at a time. Even a last reply
causing rejection must restore z. Thus b(t) ≤ h(x,z) whenever the
row uses any column of group t. Applying a single fanout bound to
all y without first fixing t would miss this restriction.

Form the coefficient matrix of the row expansions. It has independent
rows because its product with the functions has independent rows.
Choose an invertible square minor on those rows. A nonzero determinant
term assigns each row a different column with nonzero coefficient.
The row weight 1/h is at most 1/b(t) for its assigned column.
Each group has b(t) columns, so it pays at most one. Hence

    Σ_{x,z with i(x,z)=i} 1/h(x,z) ≤ W₂ ⋯ Wᵣ₋₁.

Sum over i and use the first display. This proves (P), including
all fields, without dividing by D inside a field. No relation
between public input distribution and starting seeds was assumed.

## 3 · Arbitrary early termination

Let the maximum be r≥1 and each actual alphabet at most W=CD,
C≥1. The count can depend on x, y and z. No artificial padding
letters are needed. For odd r we have

    rank A ≤ (Σ_{j=1}^r W^j)/D + 1.

When the last side varies, use **row expansion**. First
discard constant rows at cost at most one dimension. A remaining x
must cross for every seed, since a decision by Alice alone would
make that entire row constant. For each first i, expand its independent
rows as above with one function per accepting transcript of length j
starting with i, using only Bob's local compatibility and acceptance
if he halts. If Alice halts, acceptance is in the coefficient. No
return label needs to be included in the function. Each independent
row occurs at D distinct first letters. The bound follows by summing.
This row argument also applies at even r as a weaker bound.

For even r use the full-length last-reply argument again. Define
h from full-length arrivals only and weight by 1/max(1,h) so a seed
with no such arrival still counts. The denominator sum per x is
at most W+D. For each early j=1,…,r−1, there are ≤ W^(j−1)
functions for fixed i. Assign each its own group of size one.
At full length group only those y with an actual last reply.
The earlier splicing proof is unchanged. Therefore

    rank A ≤ 1 + C(C+1) ( W^(r−2) + Σ_{j=1}^{r−1} W^(j−1) ).

For W≥2 these estimates preserve the same dirty exponents within
constant factors, even with seed-dependent halting. Zero crossings
give rank at most one. Simultaneous input heads require serialization
with addresses and pending symbols charged. This argument assumes
a fixed starting side, not free movement between owners.

## 4 · What survives unlimited rereads?

A real deterministic machine with no external clock has at most W
distinct complete landing configurations per direction at a fixed
input boundary. Include a variable landing address if the cut is not
physical. On fixed x,y no landing in a direction can repeat within
a run, since that would loop. Nor can it occur on two runs from
different seeds, **even at different times**, since those identical
continuations must restore distinct labels. Thus

    Σ_z crossings(x,y,z) ≤ 2W,    average ≤ 2C.

A single exceptional seed could take more than 2C crossings.
Replacing r by this mean in (P) would be unjustified. Instead, for
m=ceil(2C/η) and 0<η<1, sum the signed outputs over seeds halting
within m crossings and divide by D. Other seeds contribute zero.
This real matrix B approximates the desired sign matrix entrywise
within η by counting the omitted fraction. Each positive-length
transcript and final sign gives a rectangle with seeds on Alice's
side, summed over z to obtain a row factor. A zero-length decision
depends on Alice alone. Therefore

    rank_R B ≤ 1 + 2 Σ_{j=1}^m W^j.

For the n-bit inner product sign H with N=2^n, orthogonality gives
H Hᵀ=N I. Project onto the orthogonal complement of the column
space of B. The squared Frobenius error is at least
N(N−rank B) and at most η² N². Thus (1−η²)N ≤ rank B. Taking
η=1/2 yields n=O(C log₂(W+1)) even with unrestricted rereads.
This is a constraint on the **clean** capacity given total space,
not a power law lower bound on total space. A serial algorithm can
still carry bits one pair at a time with logarithmic control.
This approximation is a proof about an exact machine. It neither
samples a special starting tape nor relaxes its correctness.

## 5 · Sharp coefficients and the price of the schedule

For r=2k+1 use the already registered [shift program](temporal_reuse.py)
with k pairs of d-bit words per side. Alice owns (xᵢ,uᵢ), Bob
(yᵢ,vᵢ). Its parity is the XOR of xᵢ·vᵢ and uᵢ·yᵢ, and the
bank is returned on every seed. Each party cancels its own shifts
before observing the other party's, and cancels the seed contribution
at its outermost visit. Use the zero-parity event. For r=2k+2
have Bob return the answer and bank to Alice in one more message.
The number of effective inner-product bits is n=2kd in both cases.

After reordering coordinates the matrix is (J+H)/2 with J all ones.
Subtract its all-ones first row from each later row. The determinant
is det(H)/2^(N−1), nonzero over the reals and in odd characteristic
since H Hᵀ=N I. Its rank is D^(2k). This proves the leading dirty
coefficients for fixed r with one clean bit and public rounds. It
does not prove optimal constants in C or sharpness over GF(2).
The r=1,2 zero coefficients are already attained by a constant
nonzero row. The shift and XOR maps on the mutable state can be
permutations. Nonlinearity is unnecessary for this saturation.

The abstract schedule carries d+1 bits. Physically charge the control
and addresses too. For k≥1 there are 4k word dot products and 4k
word displacements counting the two ends. All 4kd input bits are
used twice. A uniform implementation adds O(log(kd+2)) bits for
indices, heads, control and parity work. Even returning to the origin
for each bit costs O((kd+1)²) moves plus polynomial counter work.
No stored transcript, advice, real arithmetic or free seed snapshot.
With the same budget the clean approach simply carries successive
xᵢ and yᵢ to the other owner, accumulates parity and reads every
input bit once, with 2k crossings plus the requested final transfer.
A bitwise serial routine uses less space and more crossings. The
upper bound counts arbitrary local computation, including preprocessing
and adaptive input scans, without granting a bound on simulator time
from the source time. A physical layout can require extra crossings
if control strays across the dividing line.

## 6 · Checks and decision

    python3 -B -W error global_ports.py --check

[Audit code](global_ports.py) · [Exact receipt](global_ports.json).
The prefix through “bound alone cannot close C-Wall 2.” with its
final newline has SHA-256
72c5acaaf169154a94dc81c7619e35d83b69e753dafbf84c161704a5f2296f21.
These are finite checks of a mathematical argument. Only CatOS's
earlier special cases have their [Lean source](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v443_spacetime_entropy_cone_theorems.lean).
This extension has no machine-checked proof.

* All 53,824 legitimate starts returned exactly and gave the common
  answer. The code checks local determinism without giving either
  party an initial label after the first visit. It computes ranks
  mod 3. For even counts it reconstructs the Bob-compatible sets
  from those local maps and checks expansions and the column
  capacity at every observed weight threshold. The unequal four-hop
  test used h=1,2,3 with frequencies 3,47,14. The adaptive test
  exercised counts 0,1,2,3,4 on 32,128,192,96,96 executions.
* Erasing a one-bit seed before the first of four W=4 messages
  allowed equality on 4×3×3×3=108 items by forwarding a failure
  symbol on mismatch. Rank 108 exceeds the restored ceiling 64.
  The algorithm returned zero on all seeds, failing 11,664 returns.
* All seven [previous S5 matrices](tensor_workspace.json) matched
  byte digests and GF(2) ranks on rerun. An initial independent
  elimination loop read a stale pivot after replacing the row.
  The discrepancy at width 6 caught it. Indexed reads of the updated
  row matched all seven, with no change to the old receipt.

| S5 width | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Final bit at position zero, GF(2) rank | 4 | 7 | 15 | 31 | 63 | 127 | 255 |
| Final head sign bit, fresh GF(2) rank | | | | | | 127 | 254 |

With W=4 and D=2, exactly four crossings give rank at most 64.
At most four with arbitrary early decisions give at most
1+6(16+1+4+16)=223. Thus **both width-16 observables require at
least five crossings** under this port budget, even adaptively.
The grid divides the initial input into its first and last halves.
The oracle's rolling computation uses w tape bits plus head and
counters over w² cells, with all control charged. The test driver
stores dense tables solely for auditing. No claim about S5 at
unmeasured widths follows.

**Decision.** The board's proposed general improvement in the
coefficient of dirty space for odd crossing counts is exhausted
in this model. Even counts have a second exact return constraint.
Neither controls an unbounded number of visits strongly enough
to prove the [goal](GLOBAL_CONSISTENCY_GOAL.md). Avoid another
local search for better coefficients. A useful next step must
construct or exclude cheap generation of globally consistent
intermediate states, including the cost of finding them.

carrier: catalytic_tape
geometry: alternating owners and disjoint last-letter sets
tape-native loop: displace, observe under both owners, cancel, return and verify
repro: python3 -B -W error global_ports.py --check
hardware dependency: none
