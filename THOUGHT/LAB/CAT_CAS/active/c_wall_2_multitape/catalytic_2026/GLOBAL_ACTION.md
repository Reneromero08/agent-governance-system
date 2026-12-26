# Can we verify a joint action without keeping a row?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_action
CORE_TARGET: general deterministic multitape workspace and all immutable families
BRANCH_STATUS: OPEN
OFF_MOONSHOT: theoretical construction and adversarial tests, no metered submission
Research-Gate: diagnostic generation and verification of joint actions
REPRO: python3 -B -W error global_action.py --check

## Frozen question

After the [directed replay result](GLOBAL_CONES.md) and the board and
graph check, stop tuning transfers of individual cells. Carry a family
of possible boundary rows through matrix products. Seek a **uniform**
generator of exact updates for every initial row from small trials.
Check the proposed actions against the gates themselves. A single
undetected wrong answer kills the construction. Count preprocessing,
rereads, arithmetic, borrowed bits, exact restoration, query suspension
and time. Compare to clean simulation and the general square-root bound.

Prediction. Local gate identities can certify the whole row action even
when the trials alone miss an exceptional input. Short matrix indices
can be retained across earlier calls while the generator is released.
Try to disprove a universal saving by choosing the question after the
data encoding. Test arbitrary bijections of the data, distinct cuts,
adaptive choices and sums of real representations. Require a fast
multitape source and a direct escape. A representation lower bound
cannot settle the general goal.

One proof audit. No tuning. Exhaust all three-variable Boolean functions
with full and weight-one trials. Remove the local identity test on a
single hidden positive. Check a complete circuit for the actual coupled
machine at width two and every starting pair of rows. Replay the three
immutable families on all registered trials and reserve widths 9,17,35
and heights 9,17,35 with seed 260220. Distinguish local substitution
from full compilation. Require exact return for all small dirty values
and a failed undo control. Exhaust all data permutations through three
bits for the rectangle check. At four bits use all selectors on the
identity, reversal of the sixteen labels and two independent shuffles.
Reserve shuffled charts at five through eight bits, seed 260221. Delete
the nonlinear term. Verify the packed and direct products through ten
bits. Stop after these checks and the analytic bound.

## Result

**A proposed action can be verified without trusting its samples.**
Every gate must satisfy an exact identity for all incoming rows.
The earlier row need only be queried when executing an accepted
action. The search and verification scratch can then be reused by
the caller's children.

**This gives a conditional simulation and a reason to stop trying
to make one small matrix width universal.** A fast multitape source
can force an exponential dimension even if we allow an arbitrary
relabeling before a later question, several incompatible cuts,
bounded extra coordinates and approximation with bounded energy.
The very same question is answerable in logarithmic space by
regenerating overlapping features. The proof prices the representation.
It leaves the [general goal](GLOBAL_CONSISTENCY_GOAL.md) open.

## 1. Uniform transition certificates

Fix a deterministic multitape source, public input x and horizon
T≥2. Halting is absorbing. Partition time into intervals of at most
G steps. Include control, all heads and all reachable work symbols
in each boundary, with padding to m=poly(T) bits. A requested
coordinate can be a latched final answer. Supply constant extensions
to malformed codes. Use one polynomial-size, uniformly indexed Boolean
circuit per interval taking its starting row as variables and returning
the next row. It is never built in memory.

The procedure below can either certify the action or return
**unknown**. On a full certificate it uses total workspace

    O~(√G + a + (h+1)² + ceil(T/G)(r+1)) bits.                (1)

O~ suppresses fixed powers of log(T+2). The following parameters
specify the search.

* At most 2^h candidate descriptions per search, and at most 2^h
  trial prefixes and suffixes per cut. A deterministic generator
  spends a bits on addresses, orders, tests and any additional
  preprocessing. A trial means a virtual assignment accessible
  one bit at a time. A fixed interpreter can include arbitrary
  bounded programs by clocking their complete configuration count
  with a charged counter. Require termination or deterministic
  rejection independently of hidden work tapes. h,a are polynomial
  in T. No external table.
* Each accepted matrix dimension is at most D=2^r with r≤h.
  An index, as opposed to a row of D numbers, is saved at a query.
  We allow different orders in different intervals. Within each
  interval all gate tests use the same order.

For example, G≈T^(4/5), h=r≈T^(1/5) and a=O~(T^(2/5)) give
O~(T^(2/5)) **if all intervals certify**. Neither the small ranks nor
the coverage of the trials is granted. Enumerate candidate orders
and trial generators lexicographically within the limits, verify
that the order is a permutation by rescans, and keep the first
successful choice conceptually. Test all intervals before emitting
an answer. Any failure can fall back to the usual simulation on
the original input. Its cost is then charged. This is a sufficient
condition and a uniform check of that condition, not an improvement
of the unconditional comparator.

### How to obtain a local truth entry

Represent a step with tests of the current addresses, selection of
scanned symbols, the fixed transition, local writes, and updates
of addresses. Use two-sided positions and at least G extra virtual
blanks beyond any possible starting position for speculative
continuations. Saturate invalid starting control or positions by a
fixed, easily computed convention, and make the final projection
total. An internal gate of a single step, including a partial scan
for a symbol, can be evaluated with logarithmic bookkeeping from
the state at that time and single cell queries. For example a
partial scan includes the addressed symbol exactly when its index
is in the scanned prefix. Circuit indices are time, tape, address
and bit or suboperation. All have O(log T) bits.

On a virtual assignment simulate the interval prefix to obtain these
individual values. The [previous construction](GLOBAL_CONES.md#2-a-directed-test-for-several-writable-tapes)
with one chunk per epoch, chunk length near √G and a constant number
of blocks suffices. A chunk of that length touches at most two blocks
of the same length per tape. There are O(√G) epochs and the word
evaluation restores its current pool. A marked address can be
tracked by a single extra controller bit, initialized from the trial
assignment and updated on every matching write. Position fields,
off-path tests and counters cost O(log T) each. The generator is
used only for initial symbols and public data. Thus an internal gate
on an arbitrary trial costs O~(√G+a+h+1) bits. This accounts for
the simulator of the trial itself. No call to the true predecessor
is made here.

### From trials to a candidate

Use rational arithmetic. For each wire f and cut j split a word
into a prefix u of length j and suffix v. Read entries f(uv) at
the generated rows and columns. Find independent row labels I_j and
column labels J_j by greedy rank increase. Reject if the sample
rank exceeds D. If a proper cut has sample rank zero, propose zero
for the entire wire and still check it. Otherwise put

    P_j = f(I_j J_j),
    B_j(b) = f(I_(j−1) b J_j)                 for b in {0,1}.

At the left and right ends the appropriate list contains just the
empty word. Propose

    B_1(x_1) P_1^(-1) B_2(x_2) ... P_(m−1)^(-1) B_m(x_m).

The middle entries are extra trials, generated on demand. This
is [tensor-train cross interpolation](https://www.sciencedirect.com/science/article/pii/S0024379509003747).
If each sampled rank equals the full rank, the chosen prefix rows
span each full flattening. Their coefficients for a new prefix are
its entries on J_j times P_j^(-1). Induct on j by appending one bit
and changing to the next row basis. This proves the formula without
assuming nested pivot lists. A deficient table can be misleading
even when the true function is a product of one-bit predicates.

### Check identities on the entire cube

Write the proposed rational products as A_g. For an input, subtract
its known coordinate function. For a constant, subtract that
constant. For a binary gate use its exact two-variable multilinear
formula. For example, at AND set E=A_g−A_u A_v. Test

    sum over all words x of E(x)² = 0.                        (2)

This is an integer zero test after clearing the fixed denominators.
The sign of a mistaken value cannot cancel another mistake. In
particular the test works before we know that proposals are Boolean.
Induction on the actual circuit proves that all passing functions
are their exact wire functions on every word, including the incoming
word that recursive computation will supply.

To avoid a counter of m bits, expand the square into constantly
many products of at most four actions. Write V_ij(b) for the matrix
at bit j of factor i. The sum over the cube of a product is the
scalar product in increasing j of

    tensor_i V_ij(0) + tensor_i V_ij(1).

Distributivity chooses the same bit for all factors. Each combined
dimension is at most D⁴. An entry is obtained by splitting the row
and column numbers into their factor indices. Independent bits per
factor would test a different identity. The use of a common order
within an interval is essential here.

### Space for discovery, arithmetic and execution

1. Find sample ranks over the rationals. For an integer matrix R
   the degree in s of det(I+sRRᵀ) equals its rank by the sum of
   squared minors. This time coefficients are integers. For prefix
   ranks use the same test on the prefix. Greedy rows and columns
   form an invertible minor since each spans its respective space.
   Retrieve the kth selected index by scanning for rank increases.
   Charge all such repetitions.

2. Generate determinants modulo small primes by the
   [trailing-block coefficient procedure](GLOBAL_TABLEAU.md#deterministic-rank-with-no-free-elimination-table).
   Over odd primes use alternating signs. In a trailing block of
   I+sB with first index i and remaining set J, the scalar Schur
   complement is
   1+sB_ii−s² B_iJ (I+sB_JJ)^(-1) B_Ji.
   Expand the inverse as powers of −sB_JJ through the required
   degree. The product of these complements gives the determinant
   by telescoping. Split products and powers in half and sum over
   the middle index or degree. For a general square integer matrix
   take the top coefficient of det(I+sB). This also supplies cofactors
   for the adjugate. At dimension H≤2^O(h+log T), depth O(log H)
   and indices, residues and counters of O(h+log T) bits give
   O((h+log T)²) bits plus a single live entry routine. The calls
   from a matrix entry to pivot selection to truth evaluation nest
   only a constant number of these routines. There is no recursive
   chain of elimination tables.

3. Replace each inverse by its adjugate and track the product of
   the determinants as a single denominator for that wire. A k by
   k Boolean determinant and any cofactor have absolute value at
   most k!. Greedy tests have unscaled incidence entries, with at
   most 2^h terms per Gram entry. Products for (2) contain O(m)
   matrices and at most four factors at a time. Intermediate sums
   over the cube contribute at most m bits of magnitude. Thus a
   safe bound on the **bit length** of all integers to be tested is
   U=2^O(h+log T), e.g. 1024(m+2)²(2^h+2)^4 for these formulas.
   Use distinct primes until their product would exceed 2^U.
   It suffices to test U+1 primes without accumulating that product.
   There are enough with O(log U) bits. Indeed each prime power
   contribution to the central binomial coefficient for 2l is at
   most 2l, by the factorial valuation formula. Its value is at
   least 4^l/(2l+1). Taking l=(U+2)^2 suffices. Enumerate with trial
   division. Zero modulo all the primes is equivalent to integer
   zero under this bound. No test trusts a single modulus.

4. During actual evaluation use just one prime avoiding the nonzero
   denominator for the requested wire. Its bit length need only be
   O(r+log T), by the same estimate with 2^r in place of 2^h for
   the selected determinants. Find it by recomputation. The exact
   answer is already certified Boolean. Divide modulo that prime.
   Compute the requested scalar by bisecting matrix products,
   enumerating each middle index and retaining one partial scalar.
   At a leaf request the predecessor bit **before** generating the
   corresponding matrix entry. Only O((r+log T)log(m+2)) bits survive
   this level's request, including return addresses, order position,
   field choice, partial sums and control. Recompute the first
   certified description whenever required. Even its h-bit index
   need not be kept live at a predecessor call. The order and every
   test depend on public data alone. One scratch area serves all
   nonsuspended work. This proves (1).

5. For a literal loan interface translate one target bit by XOR with
   a semantic answer. A caller saves the current bit, translates it,
   compares, and translates again. Descendants borrow the current
   bits, including ancestor targets, and return them exactly before
   the parent uses them. At the last operation of a translation the
   only net change is its own target toggle. This induction works
   even with one shared bit. Failed proposals never need to change
   the loan. Include the original scratch and pool of the local
   simulator in (1). A clean result bit can replace this interface
   at the same bound. There is no separate advantage from dirtiness.

The truth routines scan the reachable input as needed, including
all seeks. There is no assumed random-access time. For fixed
parameters and polynomial input length, a deterministic terminating
implementation with U' total charged bits including positions takes
at most 2^O(U') steps by counting complete configurations. This
generous time bound includes the search, trial simulation, all
regeneration, rereads and reversals. A streamed answer of b bits
can repeat the procedure b times with a charged counter. Retained
outputs cost b additional bits. For long read-only inputs restrict
access to the reachable segment including its end status. The direct
baseline is [Williams](https://arxiv.org/abs/2502.17779) at
O(√(T log T)) for T≥n, and ordinary rolling space when the source
itself is narrower.

## 2. A question that defeats changes of coordinates

The [earlier tensor-tree test](GLOBAL_ACCESS.md#4--a-separate-obstruction-for-linear-representations)
allows a small number of repeated marks. Its sum bound assumes
a common cut. Here one calculation handles **different** cuts,
unrelated nonlinear encodings, late selection among them, bounded
redundancy and real approximation with controlled norms. It also
identifies a simple way around the result.

Let X consist of n bits and let X(t) be their binary polynomial in
increasing degree, with ordinary polynomial multiplication over
GF(2), without taking a remainder. Define

    C(X) = (X, coefficients of X(t)^3),      length 4n−2.
    Y_z(X) = z · C(X) mod 2,                 F_z(X) = (−1)^Y_z(X).

The later question z is a row of 4n−2 independent bits. For the
proof only, average uniformly over questions. The conclusion gives
a worst-case question. Neither the simulation nor restoration is
probabilistic.

**Four distinct data words never XOR to zero after C.** Unless
their sum is zero already the first n coordinates suffice. Otherwise
the words are a, a+u, a+v, a+u+v, where u,v are nonzero and distinct.
Their cubic sum is uv(u+v), a nonzero polynomial. Hence the average
product of the four signs is zero. The argument survives multiplying
F_z by any fixed sign pattern on the data independent of z.

### What is allowed

Fix a menu of M injections of the N=2^n data words into rectangular
arrays. The menu must precede z but the chosen representation need
not. Each chart j has A_j rows and B_j columns. Allow different
cuts, permutations, unused labels and arbitrary transformations
within each side. On the valid entries allow the answer predictor
to be the **sum** of real matrices G_j read at the corresponding
positions. All of them can depend on z. Even the route deciding
which summand is active can depend on X if its effect is included
in that matrix. The hypothesis does not grant a separate untaxed
classifier depending jointly on X and z.

Set D=sum_j rank(G_j), E=sum_j ||G_j||_F² / N. All entries count
in E, including answers outside valid codes. Suppose correlation
with the correct sign on the N data words is at least γ>0 for
each question. Exact prediction has γ=1. A root-mean-square error
of η<1 on valid words gives γ≥1−η.

**Bound.** For some question,

    D E² ≥ γ⁴ N / sum_j (A_j+B_j−1).                         (3)

Put the signs in the valid positions in chart j and zeros elsewhere,
obtaining S_j. Define P_j=tr((S_j S_jᵀ)²)/N². In the trace sum, every
nondegenerate rectangle of valid labels has mean zero by the four-word
identity. A repeated row or column contributes one per available
pair. The exact mean numerator is the sum over valid positions of
their occupied row size plus occupied column size minus one. Thus
some z has sum P_j ≤ sum(A_j+B_j−1)/N.

For this z project S_j onto the column space of G_j. Its squared
Frobenius norm there is at most √(rank(G_j) tr((S_j S_jᵀ)²))
by Cauchy–Schwarz on the projector and S_j S_jᵀ. Apply Cauchy–Schwarz
to the projected inner product and twice to the resulting sums.

    γ ≤ sum_j (rank(G_j) P_j)^(1/4) ||G_j||_F / √N
      ≤ (D sum_j P_j)^(1/4) √E.

This proves (3) without any assumption that the different charts'
rows align. Arbitrary high-norm cancellation is outside a bounded-E
claim.

* A single full chart split after floor(n/2) data bits has E=1
  for the exact sign. Its required rank is at least
  2^(floor(n/2)−1). A bit-valued product of width d gives sign
  rank at most d+1 by subtracting twice its result from one.
  Selector bits may occur anywhere in a common input order. Fixing
  them leaves the data cut unchanged.
* A menu chosen after z with one active full chart and the same
  balanced sizes loses at most a factor M. Disjoint exact routing
  with zero outside valid labels has E=1 as well. A subexponential
  menu with bounded total energy still needs exponential total rank.
* For one injection into n+ρ balanced bits the sign can be chosen
  arbitrarily on invalid labels subject to magnitude ≤1, so E≤2^ρ.
  Equation (3) gives log₂ D ≥ (n−5ρ)/2−O(1). In particular adding
  o(n) such redundant bits does not fix the worst case. Fully
  unrestricted real values on invalid labels require the E term.
* A binary tree of tensors has the same bound at any edge separating
  a constant fraction of the data from the rest, with the exponent
  given by the smaller side. Multiple passes can pay multiple
  indices across a cut. If q indices of dimension d suffice the
  rank upper bound becomes d^q. The result prices q log d, which
  can be large even with tiny instantaneous memory. Unlimited
  rereads are an important escape.

This is a real or rational rank argument. There is no transfer from
a fourth moment to an arbitrary finite-field rank in this proof.

## 3. The cost of a long interval on an actual multitape source

Here is a fixed program forcing the above question inside long
intervals. Its purpose is to test the **all-row certificate**, even
when the algorithm chooses interval boundaries.

Use n data bits and n successive selector blocks of 4n−2 bits each,
with n given in the public input. Initially copy those inputs onto
writable tapes, then use these tapes as persistent data. Keep a
separate one-bit accumulator. For each round read X and the next
selector block, compute Y_z on local copies, XOR it into the
accumulator and reset local work. Save the accumulator across rounds.
The final observable is a single bit. Every selector block can
change the answer at X≠0. After setup the machine reads each
selector block exactly once, in its own round.
Never let the accumulator influence later scans or control.

Each round can take O(n polylog n) ordinary multitape steps.
X(t)² simply doubles the coefficient positions. Pack X(t) and X(t)²
as nonnegative integers in base 2^b with b=ceil(log₂(n+1)). Every
coefficient of the product is at most n. The low bit of each digit
therefore gives its parity without carry interference. Both integers
have O(n log n) bits. [Harvey and van der Hoeven](https://www.texmacs.org/joris/nlogn/nlogn.pdf)
give the required multitape multiplication bound. Padding, conversion,
selection and dot products take O(n polylog n) time by ordinary scans.

Use equal fixed-length rounds R=Θ(n log^c(n+2)) for a sufficiently
large fixed c. A separate unary timer can be constructed once in
this time with extra logarithmic factors for counters, then traversed
at unit speed. Reserve subphases with fixed lengths for copying,
computation with idle padding, committing the one bit and resetting
scratch. A sweep over the whole allocated scratch region with return
to marked origins costs O(R) time. Timer and source-row motion are
independent of work symbols. If a speculative state occurs midway,
ensure reset by a bounded sweep to the marked ends on protected
tracks. Read the selector row only by the prescribed scan. Arithmetic
uses local copies. These conventions permit a restriction at an
interior time cut that fixes schedule, positions and scratch while
leaving X and a future whole selector free. They also work for a
physical run. The cost including setup is T=Θ(nR).

An interval starting inside the round sequence and spanning at least
two round lengths contains a full round. At its start fix the other
variables as just described. The wire committing that round's answer
is Y_z on the free X and z. Even if checking only the interval's
**outgoing accumulator**, the answer is Y_z plus a function of X
independent of this z, since every other selector is fixed, scratch
resets and the only persistent coupling is XOR. The sign twist is
already allowed in (3). These are functions of incoming writable
cells. A circuit for the transition must be correct on these rows
even for a given public input. It is free to ignore unreachable
rows only if the proof method changes.

For the unsplit construction in section 1 either some such interval
costs Ω(n) bits of rank index, or most of the loop needs Ω(n)
intervals. More precisely, if the interval reaching into the loop
from setup swallows at least half the loop, its √G allocation is
already Ω(√T). Otherwise at least half is covered by intervals
starting in the loop. If all these have length below 2R within
the loop, at least n/4 intervals are needed. Their stack allowance
in (1) alone is Ω(n). This even holds for variable interval lengths
when charging their maximum square-root scratch and one suspended
frame per interval. Since n=Θ(√T/log^(c/2)(T+2)), no fixed exponent
saving follows from this certificate budget on all machines.
This conclusion applies specifically to (1). Other ways of evaluating
matrix products or simulating the tapes remain possible.

## 4. A constructive way out of the obstruction

**Change the access provided by a coordinate.** The cubic coefficient
at j is exactly

    XOR over i with 0 ≤ j−2i < n of X_i AND X_(j−2i),    0 ≤ i < n.

Regenerate each requested coordinate of C with counters, two probes
at a time and one parity bit. Then the sign is a rank-one product
over these overlapping derived coordinates for a fixed z. With z
unknown, interleave each coefficient and its z bit and use a
two-state parity machine. The feature vector has 4n−2 positions.
It need never be written down. A chart with one label for each
of the original n bits was a real restriction.

The direct solution needs O(log n) total bits including addresses,
control and the outer question index. Each question costs O(n²)
symbol requests, or O(n³) ordinary steps with unoptimized movement
within the two active rows. The selector can advance sequentially.
Across n rounds charge O(n⁴) time this way. One can also XOR
selectors by coordinate and rescan the input instead. Neither method
beats direct clean evaluation by borrowing memory. For each product
u v, XOR d v into the accumulator, toggle a dirty d by u, XOR d v
again and toggle back by rereading u. This adds u v and restores
both possible starting values. Direct AND uses fewer reads.

The low-degree feature calculation also fits the
[original observable analysis](GLOBAL_CONSISTENCY.md). Its significance
here is a separation from small real matrix actions even after
relabeling. Replacing a variable by independent copies in a proposed
circuit can help. A proof on **all** independent assignments implies
the tied case if each copy is actually served by the correct original
query. One must still charge for generating the lifted circuit,
proving the substitution, evaluating its trial inputs, and suspending
any feature queries. No general efficient way of choosing this
expansion follows from the example. This identifies where the next
construction must do real work.

## 5. Reproduction and limits

<!-- Further falsifier -->
After the first checks, test a stronger consequence of the rectangle
identity before adopting it. Allow redundant data encodings and mixtures
of different cuts. Test the exact trace count with unused labels, a
fixed arbitrary sign, and the correlation bound on a disjoint pair of
layouts with different routing. Use all selectors at n=4 with three
extra bits split 3+4, seed 260222. Check the proposed escape directly.
At n=2 and n=3 exhaust data, selectors and all starting values of one
borrowed bit, recording physical input queries. The counterexample is
to the representation price only. No new tuning.
<!-- End further falsifier -->

[Executable](global_action.py) · [Deterministic receipt](global_action.json).
Run `python3 -B -W error global_action.py --check` here. Python asserts
the digests of both frozen sections and compares all computed fields.
The board and graph were checked before testing. The transfer query
gave no current match. The relevant earlier arguments were read in
[directed replay](GLOBAL_CONES.md), [tableau rank](GLOBAL_TABLEAU.md)
and [the repeated-access study](GLOBAL_ACCESS.md). The live graph's
lack of a match is no evidence against a prior result.

| Diagnostic | Observation |
| --- | --- |
| Exact cross and gate residual | All 256 three-variable truth tables were recovered with complete trials. The squared error matched exhaustive comparison on every weight-one proposal. 73 were wrong. |
| Hidden positive | A six-bit AND stayed zero on all 12 sampled words. The missed word 63 made the final gate error exactly one. Swapping two different input coordinates evaded a signed sum but gave squared error four. |
| Coupled width two | Four actual steps on both unknown rows. 745 binary or unary gate identities, 154 distinct actions, maximum dimension four. All 16 final permutations, both tapes and reversal counts agreed with the oracle. |
| Three registered families | All 28 registered trials and nine reserved trials matched. The two-bit joint update had rank two for the tested integer packing at all 120 incoming heads. |
| Nested query restoration | Two nonlinear three-bit layers, all eight inputs and 16 four-bit starting pools. All 128 results and returns matched across 50,176 previous-bit requests. Omitting just the first nested undo preserved every output but damaged 64 pools. |
| Bijections and questions | 40,346 permutations and 241,944 nondegenerate rectangles through three bits. Every four-bit layout gave mean fourth trace 112 over all 16,384 selectors. The linear-only identity control had rank one throughout. All four reserved rectangle checks passed. |
| Redundant incompatible layouts | 16 valid labels in each 128-position array. Exact mean traces 38 and 56. Minimum rank sum times unnormalized trace sum 1,080, above the bound 256 across all selectors. |
| Derived coordinates | All 2,046 words through ten bits matched integer packing. Regeneration matched 16,896 data/selector/seed triples, with 491,008 requested symbols and 74,752 restored products. Counts exclude counter work and physical seeks, included in the separate upper bound. |

The finite circuit check uses exact dense arithmetic and a tiny
truth table per wire. It checks the zero identity even for a branch
that it then discards. At width two the initial positions and
controller are the specified start. The 16 assignments span both
input rows for that one incoming controller. The larger runs
substitute local actions only, with the actual evolving rows retained.
They do not certify whole-interval ranks at those sizes. The nested
test regenerates matrices after a query on a separate small recurrence.
The fourth-moment proof concerns all dimensions. Its finite checks
use the indicated layouts. Section 1's low-space arithmetic is a
construction on paper. There is no measured crossing or simulator
speed claim.
