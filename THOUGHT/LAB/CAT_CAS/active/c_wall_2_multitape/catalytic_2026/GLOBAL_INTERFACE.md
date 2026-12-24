# What must pass between arithmetic systems?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_interface
CORE_TARGET: general deterministic multitape and balanced S5 transitions
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: theoretical transfer, code discovery and finite counterexample checks
Research-Gate: diagnostic fixed proof budget, no speed or solver promotion
REPRO: python3 -B global_interface.py --check

## Fixed transfer test

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Fixed-field obstruction](GLOBAL_PROMOTION.md).
Allow many independent fields within each round, even chosen after the
input. Permit all previous proved facts about at most b physical bits
at a time as premises, where b is any fixed constant. Charge all
generator and conversion costs. Test whether the summed support
budget now suffices for every fast source. Reject universality on a
uniform source requiring linear summed support despite the choice of
fields. Distinguish this from a general space lower bound.

For a different mechanism, discover a common closed alphabet and
its affine laws directly from finite gate tables. Supply neither the
alphabet subset nor the arithmetic. Include repeated input use,
configuration and addresses, exact restoration and a clean control.
Look for a counterexample to its transfer to the actual S5 law including
joint relabeling of head and bit. Stop on a structural obstruction.

One theoretical study. For b=1 check the complete three-bit code,
all words of a two-parent law and full unary inference in both
characteristics. Use widths 2 and 3, fresh 4, with arbitrary center
bits and both starting dirty values. Include an independent b=2
code projection check, a violated closure and a damaged-return
control, and both S5 directions with the unchanged oracle. Test the
previous port lemma's use at interior layers with small exact paths.
Do not infer asymptotic behavior from those instances. No further
parameter search.

**Analytic strengthening before code checks.** Try permitting messages
with unlimited terms provided each term depends on at most b bits.
Replace projection coverage by a Hamming ball in each code. Test the
b=2 construction by interpolation on complete balls and include the
stronger agreement-at-depth claim in the finite path audit. Keep the
three-bit example for single-bit facts only. The immutable S5 cycle
counts were already inspected. Their replay is a check, not a holdout.

## Decision

**Choosing the field afresh does not suffice if the facts that survive
between solves have bounded interaction order.** For each fixed b≥1
there is a fast, deterministic, binary-wire computation on which every
such proof needs Ω(n) summed support across rounds, even with unlimited
messages, unlimited rereads, and all fields available in parallel.
The program and its fixed alphabet can depend on b. This is not one
fixed program defeating every growing b.

There is also a constructive escape. Search the raw gate tables for
a shared, closed set of labels and a compatible arithmetic, then use
it as an invariant across the entire computation. For an affine
instance of our hard family this costs O(log² n) space. We demonstrate
discovery and conversion on a smaller, independently checkable fixture.
The [immutable S5 core](../moonshot_core/core_wall2_harness.py) fails
a necessary condition even for a common **joint** recoding into a
finite group of the same size.

Prune the specific universal bounded-message proposal. The
[overarching goal](GLOBAL_CONSISTENCY_GOAL.md) remains active.
A lower bound on the support budget of a proof procedure is not a
lower bound on machine workspace. The easy escape below is deliberate.

The AGS graph returned [parity gluing](PHASE_CANCELLATION.md) and the
[access result](../../../../_refactor/handoffs/KBQA-20261224091916.md).
Its snapshot trailed the [latest board study](../../../../_refactor/handoffs/KBQA-20261224094417.md).
We checked the committed [path lemma](GLOBAL_PROMOTION.md) directly.
That study used one field across the proof. Here the field can change
on every message. We do not flatten across different characteristics.

## 1 · What the bound covers

A bit fact states the value of one physical Boolean wire. A term is
a product of facts, reduced as functions on the Boolean cube. Its
support is the number of distinct wires involved. In round i:

* Select any fields, even as a function of the input. In each field
  take arbitrary linear combinations of local truth-table identities
  multiplied by contexts. Allow at most k_i bits per surviving term,
  with k_i≥1. The local gates and input units are present throughout.
  A local identity may use every row of its gate and all extensions
  of the coefficient field. Unlimited internal linear elimination.
* Previously exported equations may be used in any current field.
  Grant even **all** equations that follow semantically from the
  exported equations alone. They can be converted, multiplied and
  combined in any way sound on every assignment satisfying those
  equations. The grant does not include free semantic closure of
  the original gate network together with those equations.
* Export any number of identities obtained in this solve. Each
  exported function is a sum of terms of support ≤ b. Different
  terms may involve disjoint wires, so the message can touch the
  entire computation. In particular any proved predicate on b bits
  can be exported. The last query is the correct value of a specified
  physical output bit. Any use of a newly proved identity as a fresh
  contextual premise counts as another round. Pure addition within
  a solve is free.

This includes the earlier [rank solver](GLOBAL_TABLEAU.md) with unit
promotion. If a local identity has B physical wires and its context
is multiplied in before cancellation, each original local summand
can be taken to depend on at most B+k_i wires. Every surviving
indicator product contains its common context. A zero summand can
be discarded. Prior-message summands will vanish identically under
the restriction below. A semantic recognizer that reasons jointly
about the whole circuit, adding high-order invariants at no charge,
is outside this procedure.

## 2 · When connected frequencies have to agree in the interior

Choose q=2 or 3. Let a site hold a vector in a fixed-dimensional
space over F_q. Count nonzero **sites**, irrespective of vector
dimension. Take h layers of updates, each

    X_(j+1) = Aᵀ X_j,

with the same scalar matrix acting on each component. Layer zero
is fixed to zero. Suppose A expands vectors on ≤s sites by a factor
λ=2b+2 or more. Let D(0)=1 and

    D(s)=D(s−1)+ceil(log₄(s+2)),   L(s)=D(s)+ceil(log₂(s+1))+1.

The [free top boundary lemma](GLOBAL_PROMOTION.md) applies unchanged.
Its proof uses only triangle inequalities on support, expansion by
at least four, and changes of one site. A move can change the entire
vector at that site. On any prefix of i≥D(s) interfaces whose total
error weight never exceeds s, the top register has diameter at most
s along the path, even with no endpoint constraints.

Over a coefficient field of characteristic different from q, pass to
an extension containing a primitive q-th root of unity. Index characters
by a vector at each site, pairing all components in the exponent.
Connect frequencies of support ≤K if their difference is a linear
combination of the component equations of **one** site update or
one input site. This allows a whole vector increment at once.
A function on ≤K sites vanishing whenever that site law holds has
coefficient sum zero in every connected component. Indeed eliminate
the defined site from the exponent. Restricted characters coincide
exactly within cosets of the defining rows. Distinct remaining
characters are independent by summing over the free coordinates.
This argument is local to one law, including all its output bits.

**Interior agreement lemma.** If v,w each have weight ≤ b and are
connected in this graph, they agree at every layer j≥L(K+b).

To prove this, start at v and accumulate the changes of equation
multipliers in vector registers a_j, starting at zero. An intermediate
frequency u has

    u_j − v_j = a_j − A a_(j+1),      a_(h+1)=0.

The sum of the disagreement weights is at most s=K+b. Project onto
the first i interfaces, ignoring moves above the top as pauses.
By the diameter assertion, |a_i|≤s at the end for every i≥D(s).
Write δ=w−v. At any i>D(s) with a_i nonzero,

    |a_(i−1)| = |δ_(i−1) + A a_i|
              ≥ (2b+2)|a_i| − 2b ≥ 2|a_i|.

A nonzero multiplier more than log₂ s layers above D(s) would force
more than s sites there. Hence high multipliers vanish, and so do
the corresponding δ_j. The argument covers endpoints touching many
different times. It needs neither a gap in their union nor a promise
that the target is at the top.

**Consequence.** If a proved function has a character expansion of
weight ≤b, set all variables at layers j<L(s) to zero. Each character
then depends only on its deep frequency labels. Within any connected
component all terms of the function now give the same character.
Their coefficients sum to zero. Thus the restricted function
vanishes on *every assignment* of the remaining vector sites.

## 3 · Two different arithmetic restrictions through every bit

Fix b. Use Boolean blocks of length m=16b. Let the two actual labels
be u₀=0^m and u₁=1^m. For each t in {0,1} and q in {2,3}, make a
code C(t,q) containing u_t and a complete radius-b Hamming ball.
The four balls are centered at the four strings with ones in a
different quarter and zeros elsewhere. Distances between centers
are 8b. Neither actual label lies in a ball. For fixed q pad both
sets to the same power q^d of size at least one plus the ball volume V,
using previously unused strings in lexicographic order. This fits:
V ≤ (16e)^b, and 12(V+1)<2^(16b). The only intersections are the
shared u_t at fixed t. Give each code an injection from F_q^d onto
it with zero sent to u_t. All choices depend only on b.

A radius-b ball determines every multilinear polynomial of degree
≤b over any field. Complement the coordinates indicated by the
center. On the resulting ball around zero, evaluation at the
indicator of a set S sums coefficients over its subsets. Increasing
size recovers each by subtraction. Complementing a coordinate
preserves degree. The Cartesian product of such balls, one per
remaining block, contains the whole global radius-b ball around
their concatenated centers. Consequently no nonzero degree-b sum
can vanish on that product. Merely covering all b-coordinate
projections would suffice for a predicate on b specified bits.
It would not justify the stronger statement about long sums.

Choose a constant d₀=2λ+7 and d₀ public permutation lists on n sites.
Take A's column i to count their images of i. For u≤α n, the chance
some u columns have their images in just r u rows, r=d₀−3, is at
most

    binom(n,u) binom(n,ru) (ru/n)^(d₀ u)
        ≤ [e^(1+r) r^3 (u/n)^2]^u.

The bound follows by independent uniform permutations and sampling
without replacement inside each permutation. Choose constant α>0
with rα<1 and e^(1+r) r³ α²<1/3. The geometric sum is less than
one. Hence lists exist with more than ru neighbors for every such
set. More than (2r−d₀)u=(d₀−6)u rows receive one incidence, so
every nonzero vector on those sites expands by at least λ,
simultaneously for both q and any vector dimension. These lists
are read-only input. No sampler or free advice goes to a simulator.

For each site, take the ordered d₀ input blocks. Whenever they are
all in the q family, decode them as (t_i,z_i). Return the label

    encode_q( f(t₁,...,t_d₀),   sum_i z_i ).

Here f is a fixed Boolean gate. On a tuple of actual labels the two
definitions agree, since every z_i is zero. Complete mixed tuples by
any fixed rule, for instance zero. This is a deterministic total
constant-arity table. Output each physical bit by a separate gate.
Actual inputs use the two labels, with the bits t arbitrary. Every
actual evaluation stays on the two labels. Taking f to be XOR gives
a simple nonconstant example since d₀ is odd. The proof needs no
affinity of f.

## 4 · Why changing fields cannot rescue short messages

Fix actual data. Initially fix layer zero to its true labels. After
round i we claim that fixing a certain initial segment to its true
values makes **every exported equation identically true** on arbitrary
Boolean assignments above the segment. This is stronger than saying
that the solver has failed to derive any individual bit.

Assume the claim at the start of a round. Keep that segment fixed.
Pick any field in this round. If its characteristic is 2 choose
q=3, otherwise q=2. At each unfixed block whose true value is u_t
substitute its code C(t,q) with a free vector z at that site. Every
earlier message and any of its semantic consequences are identities
under this substitution, even if proved in different fields. The
use of actual t is only a separating argument. The solver does not
receive these values.

A remaining gate holds whenever the corresponding vector sum holds.
A gate crossing from the fixed prefix into the first free layer uses
the zero input law for its deviations. A local summand therefore
vanishes on one vector law. It depends on at most K=B+k_i vector
sites. The exported function has character weight ≤b because its
physical terms use at most b bits each. Apply section 2 to the suffix,
with the first free layer indexed zero. Fix the next L(K+b) layers
to their true labels. The export vanishes on the product of all
remaining codes. By section 3 it vanishes on the entire remaining
Boolean cube. This conclusion no longer mentions the field. It
holds simultaneously for arbitrarily many messages from every field.
It proves the induction.

Use h=n ceil(log₂(n+2))+1 layers. If some K+b exceeds floor(αn),
that round already costs Ω(n) for fixed B,b. Otherwise the paid
advance of the fixed segment is at most

    sum_i L(B+k_i+b) ≤ C_b log(n+2) sum_i k_i,

since k_i≥1. While the output is above the segment, its correct
literal is not an identity on arbitrary remaining bits. Thus success
requires sum_i k_i=Ω(n). This bound is on the interface and the
specific certificate budget, including the adaptive choice of what
to communicate. It does not price every possible representation of
a message by the number of terms used to write it.

## 5 · Multitape realization and representation caveat

Use the [sort and merge schedule](GLOBAL_PROMOTION.md) with d₀
public permutation lists. Duplicate the fixed number of payload
tracks as separate tapes so that each cell holds at most one data
bit. Public labels, key comparisons, control and movements do not
depend on the payload. Route the requested bits into d₀m streams
in destination order. Scan the heads simultaneously. The machine's
fixed transition table writes each destination bit directly onto a
separate tape. Keep no accumulated decoded label in the control.
Copy the written bits into the next round's stream as needed.
The bound is O(n log² n) time per layer and O(n log n) storage,
hence T=O(n² log³ n), with constants depending on b. The large
constant table is finite program data for fixed b. Count its full
size if b is varied. All input validation and routing use the public
format. One can form the initial labels by copying the input bit m
times, and take any final bit of the desired site as answer.

For the corresponding time-unrolled circuit, use a single fixed
truth table per output of the machine transition, mask individual
cells by scheduled flags before OR, and retain the individual Boolean
tracks. Substitute public values for control and routing and a copy
of one logical bit for each data-bearing physical wire. A masked
read returns either one bit or a constant. Assign each transition's
write to its named logical output bit. The gate producing it holds
whenever that one block table holds. All other copy equations are
identities or input units. A product on b physical bits therefore
pulls back to degree ≤ b. Any semantic use of earlier messages
remains sound under substitution. The induction applies on the
logical wires. Exposing a joint word as one primitive label, a wire
for membership in a code, or hidden intermediate gates combining
payloads changes the representation. The proof explicitly does
not rule those out. That distinction matters for the escape.

For each fixed ε>0 in the target range, T^(1/2−ε)=o(n). Thus no
universal small-sum bound here can establish the target by the
[earlier sufficient condition](GLOBAL_TABLEAU.md). We have neither
a space lower bound on evaluating the messages implicitly nor a
lower bound on all simulators of this same program.

## 6 · Constructive escape and full cost

The previous proof allows perfectly informed arithmetic choices.
What it withholds is a proof rule for carrying a high-order invariant
over the whole computation. For a fixed finite gate alphabet, try
the following different rule.

1. Read the distinct labels on the initial inputs. Enumerate prime
   p no larger than the alphabet size M and injections from the p
   residues into the M raw labels. Require coverage of all starting
   labels and closure on every possible tuple of the chosen subset,
   for every relevant gate table.
2. In these coordinates get the constant from the all-zero tuple
   and the coefficients from the unit tuples. Check the predicted
   affine expression on **all** p^d tuples for arity d. This verifies
   the invariant by induction over every step. Multiple passing maps
   give the same physical answer on these inputs. If none passes,
   report unknown. The method is not a general decision procedure
   for all kinds of useful structure.
3. Add one homogeneous coordinate, kept at one, for the constant.
   Generate a scalar matrix entry when needed from the label table,
   wiring lists and discovered coefficients. Bisect the time interval
   and loop over the middle index for each entry. Reread the base
   labels when summing a requested final coordinate. Decode the raw
   answer. This uses no matrix of stored powers.
4. For two consecutive regions try every pair of charts if needed.
   Scan the physical conversion table on the first chart and the
   observed side labels to bound the second starting alphabet. To
   evaluate an entry of the second input, recompute just its required
   first-region output, apply the actual conversion and decode in
   the second chart. Checking a superset of possible inputs is safe
   but may reject a usable chart. In the fixture the first passing
   pair suffices. No symbolic oracle supplies either internal map.

For the XOR choice of f in section 3, the two actual labels support
an affine chart. Discovery needs no supplied partition of all labels
into codes. In fact the program-aware direct baseline can discard
the coding and power the binary linear map directly. Our bound is
on the specified low-order proof language, with an explicit
alternative for the *same* family.

**Accounting.** One alphabet requires at most
P(M)=sum over primes p≤M of M!/(M−p)! candidate injections. Including
closure and affine verification costs O(P(M) M^d poly(M,d)) logical
operations per fixed table. Charge raw scans for input-label coverage,
access to tables, inverse labels and checking all distinct gate kinds.
For two regions the worst search can multiply the candidate counts.
A mask of M bits, an injection and its inverse, counters, tuple and
coefficients cost O((M+d) log(M+2)) bits per live chart. A table with
M^d entries of log₂ M bits is read-only, not free if generated. This
can be enormous for section 3. It is a fixed constant in n. For any
unbounded alphabet this term must be counted again.

After setup, width n and height h use O(log(h+1)) frames of
O(log(nh+2)) bits, including the loop index, two addresses, field
values, control and intermediate answers. Physical scans to generate
a leaf from public wiring cost O(n log² n) steps with binary counters.
There are at most (2(n+1))^ceil(log₂ h) leaves per matrix entry.
A single full answer coordinate requests n+1 top-level entries.
The two-region implementation requests n+1 outer entries and n(n+1)
inner entries, reading n² first labels and n second side labels in
the arithmetic stage. Search scans are additional. An outer entry
finishes before an inner query starts. Only the outer sum, loop
index, charts and positions survive that query. General nested
conversions cannot be declared free on this basis. For these two
regions and polynomial h the total is O(log² n) bits and
2^O(log² n) time with fixed tables. No floating-point precision,
precompiled answers, saved input history or free address oracle.

The clean scalar version adds coefficient times input residue.
For the restored variant write that residue as a, its low bit as
v and the dirty bit as z. Subtract c z, toggle z by v, add c times
the toggled bit, undo and add c(a−v+2zv) modulo the discovered prime.
The total is ca for either seed. Each input contribution costs two
toggles, three modular updates and the correction. The clean version
does less work. No catalytic saving. A rolling direct implementation
is faster with linear live labels. The special finite path fixture
also admits the Pascal formula used by the audit. No timing or
universal crossing claim follows.

## 7 · Executable checks and falsifiers

    python3 -B -W error global_interface.py --check
    python3 -B -W error global_interface_audit.py

[Generator and checks](global_interface.py) · [Receipt](global_interface.json)
· [Independent replay](global_interface_audit.py).

**Small code.** Use labels 0 and 4. The binary code sets are {0,7}
and {4,3}. The ternary sets are {0,1,6} and {4,2,5}. The first member
is always the true label at zero deviation. The two-parent table
computes XOR on the central pair and addition on the deviation.
All 64 rows are supplied to the recognizer without code metadata.
Each code projects onto both values of each bit. This tiny code
tests individual facts only. It lacks the large balls used above.
The full constant-plus-unary evaluation matrix on the nine physical
bits has no nonzero linear dependence over either F₂ or F₃. Even
after supplying both input labels as separate units, static order-one
linear combinations force none of the three output bits on all four
central pairs. Substituting inputs into the gate before taking the
span would be a different operation.

**Actual conversion.** The second table has a ternary subset ordered
as (6,3,1). The interface uses the leading bit of a raw first output
and a side value. Each region runs n−1 layers of adjacent sums with
last-site copy. The enumerator sees the raw tables, region boundaries,
wiring, labels and side values. It is not given either prime or subset.
Changing one entry to violate closure, or changing XOR to OR on the
central pair, rejected discovery with both original labels required.
These are negative controls for this recognizer.

| Width | Joint inputs | Seeded runs | Changed by flipping first input | Damaged by erasing bank |
|---:|---:|---:|---:|---:|
| 2 | 36 | 72 | 36 | 36 |
| 3 | 216 | 432 | 216 | 216 |
| 4 | 1,296 | 2,592 | 1,296 | 1,296 |

Both methods matched direct label iteration on every run, with
the restored version returning the bit before erasure. Discovered
primes were 2 then 3 in all cases. The independent binomial formula
reproduced all three output counts at every width. The flip test is
on raw labels. In particular the intermediate result really matters.

**Stronger direct control.** On this particular adjacent-sum fixture,
let S shift toward lower indices, filling with zero. Each region
applies (I+S)^(n−1). In characteristic p the coefficient of S^j
is the product of digitwise binomial coefficients: expand
(1+z)^(n−1) as the product of (1+z^(p^i)) raised to digit i of n−1,
using the vanishing interior binomial coefficients of the p-th
power. Exponents are unique in base p. For p=2,3 each digit weight
comes from a constant table. The separate two-loop audit regenerated
each inner sum in place and matched direct iteration on every joint
input. With this law known, the digit algorithm uses O(log n) bits,
n(n+1)/2 first-input probes, n side probes and O(n² polylog n)
steps with sequential rewinds and charged counters. The generic
scalar-power construction loses to this specialized control. The
same digit optimization can also be applied after discovering the
two charts. It gives neither method a catalytic advantage.

**Higher-order and path audit.** For b=2 the 32-bit construction gave
two binary codes of size 1,024 and two ternary codes of size 729.
All four balls gave rank 529 on the constant, linear and quadratic
columns, independently over 2 and 3. This tests interpolation, not
the full giant gate table. For width four and six layers enumerate
every frequency of weight at most three and every admissible move.
Use each site plus the next two cyclic neighbors. In both arithmetic
systems the deepest layer at which connected weight-one endpoints
differed was 2. For weight-two endpoints it was **6**. This small
system violates the stronger expansion hypothesis. In particular,
a gate equation on four sites can be split between two pairs.
Identity wiring allowed changes through 6 even for weight one.
The binary enumeration covered 3,683 vertices, the ternary 27,777.
These checks are not evidence of asymptotic expansion.

## 8 · The actual S5 obstruction

Let L and R be the two permutations of all 240 joint (head,bit)
states in the core. For a finite group a bijective affine map is a
translation followed by an automorphism. If it fixes p, translating
by p identifies its fixed points with the fixed subgroup of the
automorphism. Its number of fixed points is then a divisor of the
group order by the coset partition. Every power is again affine.
Conjugating by any bijection preserves these counts.

| Permutation | Power | Fixed states | Divides 240 |
|---|---:|---:|---|
| L | 2 | 18 | no |
| R | 17 | 17 | no |
| L R⁻¹ | 3 | 18 | no |

The first two rows exclude even a separate joint conjugacy for each
direction. The last row excludes a common input chart and a common
output chart that may differ from one another. If both transitions
were affine bijections between the same two group charts, their
relative permutation on the output group would be affine. This is
stronger than testing head and bit labels separately.

The independent tuple implementation decomposed all three permutations
into cycles. For example L has nine 2-cycles and no fixed points.
The first 13 bits can leave any of the 120 heads. Exhausting all
16,384 width-14 words also realized all 240 input pairs of the first
reverse step. The full oracle agreed through widths 1–6 on 126
instances. The count obstruction concerns a bijective chart using
exactly these states. An embedding in a larger space, an invariant
solely for the final observation or charts that vary with individual
steps are still open. No larger group-coordinate computation is
claimed.

**Decision.** Finding the scalar arithmetic was easy once the right
set of admissible labels was visible. The outstanding difficulty is
how to discover a useful invariant on a *joint* state without paying
for every state or for the history defining that invariant. The next
mechanism should make a prediction about complete computational
histories or the required final observable. Stop tuning small
alphabet scans. No QEMU, Lean or general lower-bound claim here.

carrier: catalytic_tape
geometry: invariant subsets and the order of facts exchanged between fields
tape-native loop: observe, toggle, observe, undo, correct, return
repro: python3 -B global_interface.py --check
hardware dependency: none
