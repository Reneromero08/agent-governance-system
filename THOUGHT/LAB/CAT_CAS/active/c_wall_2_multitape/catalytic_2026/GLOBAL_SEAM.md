# What it costs to expose the converged seam on a borrowed tape

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_seam
CORE_TARGET: balanced_s5_pingpong and the CatOS forward band
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: literal exposure of the contraction and direct polynomial representation only
Research-Gate: diagnostic space at a common representation across asynchronous runs
REPRO: python3 -B -W error global_seam.py --check

## Frozen question

[CatOS v4.46](../../../../_refactor/handoffs/CATOS-20261226012601.md)
proposes solving a triangular seam system. How much of the initial
tape has to be kept elsewhere as the iteration converges? Predict
exact loss of one symbol per round for this head action. Allow
different arrival times, any number of auxiliary dirty bits and
arbitrary rereads. Compare the bijective residual, an explicitly
saved suffix, and direct rolling computation. Test if a polynomial
of sublinear degree in the original input can give even the first
head in any fixed injective encoding.

One bounded proof check. Compare alternating and all-forward three
sweep bands with the actual generators. Use all 14,400 two-head
seams on row 1010 with identity start, and row 01001 with a
transposition start. Check image, multiplicities, saved suffix,
fixed point, residual, two-iteration contraction and the Hamming
balls. Try erasing the suffix and removing the immediate head
dependence. On the forward sweep verify both controlled words at
all 120 starts and reachability in exactly 13 steps. Stop on any
discrepancy. Keep the polynomial question separate from space.

### Additional construction fixed before the first run

For all-forward sweeps use the prefix of the very same seam as
working heads in a column traversal. Update the next register
additively then undo all columns by rereading the original input.
Require O(log(wk+2)) live clean bits and O(wk²) physical work for
k seam symbols, in addition to the k heads. Compare to the direct
inversion that keeps the row. Require the correct residual and
inverse, two-sided exact return and a clean initial head on return.
This is an arbitrary-argument permutation. Check whether it reveals
the designated zero-argument answer for every starting tape.

At both widths above exhaust every pair of seven-bit codes with a
total 128-letter extension and every legal 120-letter pair on the
original. Add k=1,3,7 with zero, maximum, and patterned residues
on row 0110101. Test omission of the column inverse and count
when a nonzero seed produces the whole target. Stop after this
audit. Do not assume a free zero input or an alternating traversal.

## Result

**We can implement both directions of the all-forward residual
permutation on the actual borrowed bank.** No second seam or row
is required. With k=b−1 seam heads and row length w the implementation
uses 7k dirty bits, O(log(wk+2)) clean bits and O(wk²) time for k≥1.
Applying its inverse restores the initial tape for **every** bit
pattern. The zero-residual fixed point is correct for the original
S5 action. Only the all-zero argument yields that whole point.

**Exposing the actual converged row of heads has a separate cost.**
For either movement schedule, after t contraction steps the size of
each fibre is exactly 120^t for 0≤t≤k. Under the explicit representation
below, restoration forces at least t log₂ 120 additional bits at the
instant of exposure, even allowing different times for different
initial tapes. At t=k this removes the desired sublinear-clean saving.
Prune physical convergence of the whole pool. Keep the
[persistent goal](GLOBAL_CONSISTENCY_GOAL.md) active. The one-coordinate
problem with masked intermediate states remains open.

## 1 · What a seam represents

The [CatOS definitions](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_catalytic_dageval.lean#L488)
assume strict triangular dependence and establish convergence, uniqueness
and a residual bijection. The [executable band](../../birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v446_monodromy_ddim_and_dageval_suite.py#L41)
uses an independently supplied starting head for each sweep after the
first. I inspected the definitions and tested the underlying cell rule
independently. No new Lean run. The graph surfaced the v4.46 card.

Fix the input, first head Q₀ and directions. Candidate Q_j starts sweep
j+1. The vector M(Q) contains the outgoing heads of sweeps 1 through k.
Inside each sweep the incoming row determines the word of generators
before any write is used again, since each cell is visited once. So

    M₁ = constant,     M_{j+1} = Q_j G_j(Q₁,…,Q_{j−1}).

Here G_j is the group product of that word on the row left by the
preceding sweeps. It may be highly nonlinear. For fixed earlier heads
the immediately preceding head acts bijectively. This additional
fact is specific to the [cell law](../moonshot_core/core_wall2_harness.py#L153).
An arbitrary strictly triangular function can be constant everywhere.

Use codes 0 through 119 for the permutations. The residual uses
**integer subtraction modulo 120**, independently of the group law.
For Y=R(Q) write

    Y_j = Q_j − M_j(Q),      Q_j = Y_j + M_j(Q)    (mod 120).

Forward substitution gives exactly one Q for every Y. For Y=0 these
are the physical head values. The last sweep still has to run if the
requested answer depends on it. The residual bijection alone gives
neither a memory budget nor a free clean argument.

## 2 · Exactly how much information is lost

Induct on t. The first t entries of M^t are the true heads. Every later
entry i has the form Q_{i−t} times a group element determined by earlier
original entries. Substituting this into the preceding display for M
advances t by one and preserves the property. One can therefore recover
the first k−t original entries from the unfixed suffix by successive
right division. The final t entries of the original input never appear.
Thus the image is the full set with t fixed symbols and each fibre has
size 120^t. Saving those last t input symbols makes the representation
injective. This is a capacity statement. Actually computing the
decoder can require more work.

Suppose a deterministic halting algorithm accepts each initial seam
along with d additional arbitrary borrowed bits. It must restore both.
At some point it displays M^t(Q) in a designated k-symbol register
with one physical representation per symbol. Pick one such instant
per seed. Two distinct seeds cannot have the same **complete**
configuration at their chosen instants. Otherwise their identical
remaining executions restore the same tape. This holds for asynchronous
exposures too. Count the program counter, every work and input head,
any clock, readable output, suspended caller, temporary state and
precision in the remaining c bits. The fixed input and its contents
are common to the seeds. Counting gives

    120^k 2^d ≤ 120^(k−t) 2^d 2^c,       c ≥ t log₂ 120.

The same count applies if the displayed facts need only agree with
the fixed point on any a positions. The positions can depend on the
seed. Replace the image size by the number of eligible physical words

    V = Σ_{i=a}^k binomial(k,i) 119^(k−i),    c ≥ log₂(120^k/V).

In particular, choosing the time or retrying cannot make every seed
hit the all-zero argument for free. For another register encoding count
all physical words accepted by its decoder. A fixed injective encoding
has the same bound. Multiple representations, external schedules or
seed-dependent side information must be charged or explicitly included
in the count. A 7k-bit bank can be tested just on its valid seeds
when the required exposed heads are canonical. Requiring a fixed
binary register value for every binary seed would cost the full 7k.

## 3 · Constructive in-place inversion

For the forward schedule all k rows can be processed by columns.
To get M_j from the current prefix, use the clean head Q₀ and the
**actual first j−1 slots** as successive working heads. For each input
column load the read-only bit and pass it down these j heads. Every
cell uses the actual transition

    q' = q g_b,        b' = b XOR l(q').

The updated heads are exactly the heads after that column in the j
successive sweeps. This follows by column induction, since the
preceding row's same-column write is precisely the next row's read.
The last head after the last column holds M_j. No output row or
letter list is needed.

Each cell is a reversible transformation of head and bit. Given q',b'
first recover b by XOR with l(q'), then multiply q' by the inverse of
g_b. At the end of a forward column, erase the terminal bit reversibly
by XORing the updated heads' predicates on the return walk and the
original read-only bit. To undo the column, compute the terminal bit
again from that input bit and the updated predicates. Walk upwards,
applying the inverse cell at each head, and clear the recovered top
bit with the input. Undo the columns in reverse order. A procedure
which instead keeps the incoming bit and simultaneously outputs the
old head and outgoing bit could restore the full column yet fail to
be a reversible local gate. The replay uses the bottom-up inverse.

**To compute R⁻¹(Y)**, visit slots j=1,…,k. The prefix already
contains Q. Perform the column traversal, add the outgoing code to
slot j and undo the traversal. The addition can use the adjacent
head as its control without overwriting it. The prefix is restored
and slot j now holds Q_j. **To compute R(Q)**, go from k down to 1,
subtracting instead. No traversal touches the slot it is updating
until that controlled add or subtract. The direction guarantees that
all required earlier slots still have exactly the intended values.
Consequently either composition restores all input words.

A head has 120 legal states. To support every 7-bit pattern on a
binary bank use an explicitly different **128-symbol extension**.
Codes 120–127 have identity action and zero flip. Use addition modulo
128 throughout that version. The extended map is again triangular
and bijective, with a reversible cell on all 256 head/bit pairs.
At zero argument induction keeps all heads valid, so its fixed point
equals the original one. At nonzero arguments the two residue systems
can differ even for legal codes. The code audits them separately.
An alternative if the precise 120-ary map is required on legal words
is to leave the entire bank unchanged on invalid inputs, using a
charged validity scan. The two domains are disjoint and invariant
under that alternative.

### Full cost and strongest direct comparison

A single application visits w k(k+1) head cells in the forward and
inverse calculations of the columns. Predicate scans and head returns
have the same order. There are 2k row traversals plus positioning,
and k controlled constant-size additions. Head and symbol tables
are fixed permutations of a constant alphabet. Row and slot indices,
loop bounds, directions, tape positions, the initial head, one bit
and finite control cost O(log(wk+2)) live bits. Sequential walks
with binary counters suffice. No numerical approximation or
instance-specific table is used.

For each prefix use a binary down-counter and an up-counter for the
two opposed walks. Increment one while decrementing the other, then
exchange roles. Each full walk of length j costs O(j) by binary carry
amortization with the counter heads returning to the low bit. Track
the high nonzero position with a marker when deleting a leading one
so testing zero adds no long scan per step. Initializing the counters
costs O(log(j+1)) per prefix. The input sweeps use read-only end
markers. This gives O(wk²) time on a fixed number of ordinary binary
work tapes in the stated space. Directly composing the map and inverse
doubles that time. If the row is a virtual previous-band oracle, also
charge 2kw requests per application and the state at every request
as in the [composition audit](GLOBAL_BANDS.md).

The clean rolling baseline uses w+O(log(wk+2)) bits and O(wk) visits
to produce the true heads and last row. For an arbitrary input residue
it can read the next Y_j, add it to the last head, and emit Q_j with
the same row storage. A **clean k-head bank initialized to zero**
also solves the seam problem directly by the column method. Total
space is still linear in k. Only the amount of *clean* space that
must survive across calls is potentially different. The in-place
permutation generates Q* as the entire bank for precisely one
argument. No argument here extracts its designated coordinate at
arbitrary Y. Alternation also destroys the simple common column order.
The capacity count in section 2 holds for both directions.

## 4 · Direct low-degree interpolation has a separate obstacle

For an all-forward band, consider **only the first outgoing head**
as a function of its w original binary input letters. Fix any
injective vector code C for the head over a field. Suppose every
component is given by a polynomial on those inputs. One component
must have degree at least floor((w−13)/5) when w≥13. In characteristic
two replace 5 by 2. This also applies to the first component of the
zero-residual solution. Here is a direct proof.

Use the [literal generators](../moonshot_core/core_wall2_harness.py#L163).
The five-letter word xxxxx multiplies on the right by identity at
x=0 and a transposition at x=1. Outside characteristic two let S
be translation by that transposition. For n successive independent
blocks the top multilinear coefficient is (S−I)^n C at the starting
head. For n≥1 this is (−2)^(n−1)(S−I) C, nonzero by injectivity.

In characteristic two, the two-letter word xx gives a 5-cycle at
zero and identity at one. Let S translate by that 5-cycle. Now the
coefficient is (I−S)^n C. It is nonzero as a function of the starting
head, since for a power of two m≥n, (I−S)^m C=(I−S^m)C is nonzero
by injectivity and coprimality. Choose a starting head where the
coefficient is nonzero. Every head is reachable by **exactly 13**
fixed letters from any current head, so use surplus fixed letters
first, then steer, then place the n blocks. Identifying letters and
fixing a prefix cannot increase multilinear degree.

This restricts one global polynomial in the **original input**.
The first head alone is a trivial streaming computation. The argument
leaves open low individual degrees, many successive low-degree maps,
group programs, polynomials in seam variables, coded representations
with input-dependent decoders and other ways to extract one answer.

## 5 · Evidence and falsifiers

[Replay](global_seam.py) · [Receipt](global_seam.json) ·
`python3 -B -W error global_seam.py --check`. The fixed plan including
the added construction, through the newline before the next blank
line, has SHA-256 `731fc71330d85783bdc4541e89d8a5e9b470f8a30d8204fbb42897536ac81caf`.

- All four two-head panels had image sizes 14,400 → 120 → 1.
  Saving the dropped suffix kept all 14,400 cases distinct after
  one step. With constant feedback that control kept only 120.
  Exactly 14,161, 238 and 1 initial pairs agreed in 0, 1 and 2
  positions respectively. Residuals retained all 14,400.
- All 123,172 round trips over 61,586 cases restored exactly. The
  complete target appeared at exactly the ten zero inputs across
  the ten panels. The 128-symbol trials exhaust both seven-bit slots
  at widths four and five. Larger k tests use the declared probes.
- **Failed negative control recorded.** Initially the audit expected
  skipping the undo to damage some seed in every two-head panel.
  The width-five row 01001 with the transposition start writes 00000.
  The second sweep multiplies by the fifth power of the 5-cycle,
  which is identity. Omitting the undo leaves the borrowed slot
  correct there. On 1010 the multiplier has code 92. Every valid
  first slot then changes and the extra eight codes stay fixed.
  The revised assertion checks this exact count on the same inputs.
  Across all panels 29,772 omissions failed. No case was discarded.
- The audit checks the controlled words and all 120 starts. The
  128-symbol cell and its inverse were tested on all 256 pairs.
  Astra at Max reviewed the mathematical summaries and identified
  the reversible local implementation. I checked it against the
  independent row computation. Python objects and oracle copies
  are verification machinery. The workspace accounting is analytic.
