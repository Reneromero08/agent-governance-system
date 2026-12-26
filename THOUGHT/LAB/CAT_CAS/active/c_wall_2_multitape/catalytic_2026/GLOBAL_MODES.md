# Can a sum over correlated errors recover just the answer?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_modes
CORE_TARGET: general deterministic multitape simulation and balanced_s5_pingpong
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional uniform construction and limits, no general solver claim
Research-Gate: diagnostic exact signed reconstruction with no tuning
REPRO: python3 -B -W error global_modes.py --check

## Frozen question

[Goal](GLOBAL_CONSISTENCY_GOAL.md) · [Rare checkpoint proposals](GLOBAL_MASS.md)
· [Earlier probe test](GLOBAL_PROBE.md) · [Rank algorithm](GLOBAL_TABLEAU.md).
Generate correlations from the computation itself. Allow cancellation
rather than insisting that a positive proposal hit the whole row.
Require a uniform final-answer calculation with no history, random
seed, important masks or rank bound supplied as advice. Charge every
suspended caller, generator, index, input rescan and bit of precision.
Compare with direct evaluation, affine elimination and the same method
when large descriptions must be retained.

Predict that a triangular Boolean computation with duplicated wires
admits a deterministic search through small descriptions of its
nonzero signed contributions. Try to recover the contribution, sign
and exact squared mass of each without storing a trajectory. Require
a check that detects any missed contribution. Try to break discovery
by sharing products, varying both operands, injecting affine feedback,
duplicating a mode, discarding signs, or stopping at low rank.
Test whether even a single final bit can force exponentially many
terms under all encodings with only affine input injection. Check an
escape using input-dependent controls and compare with clean space.

One bounded theory test. Compare directly enumerated error functions,
a full transform, a count of preimages of the proposed generator and
the compressed search on every four-wire circuit with two input wires,
two subsequent arbitrary multilinear gates and last-wire output.
Use all four inputs. Add dense five-wire circuits on all three-bit
inputs, distinct and shared controls, and a parity-of-products family.
Check field sampling on all small linear images within the cap and
check exact restoration on both answers. On the immutable S5 machine
check the terminal bit with all generator suffixes, a rank witness
on every sweep through the registered sizes, and full oracle replay
on both trials per size. Reserve widths 17 and 33 with changed inputs.
Stop if the search retains a compulsory square-root term. No expansion
of a failed table or instruction-count tuning.

Finite conventions fixed before execution. Compile the cubic monomial
of the four-wire table when present with an auxiliary AND. Five-wire
controls use all quadratic terms in each non-input gate and all affine
masks in the last gate. Check the powers sampler on every binary
matrix with four columns and two rows at rank up to two. The census
can deduplicate sample points and identical circuits across input
constants before replay. Use the compressed field images explicitly
where the field dimension is below the point length and an identity
chart for a full-length search. For width 17 and 33 use both alternating
and single-last-one inputs. Use all initial patterns of a three-bit
loan for an accumulator audit on the parity examples through three
pairs. A separate table-free proof must justify the general bounds.

## Decision

**There is a deterministic way to discover the signed contributions
and know when the sum is complete.** Let K be the number of nonzero
Walsh coefficients of the answer as a function of errors in the
specified calculation. The answer at zero error costs **O(log K +
log² T)** total work bits and **2^O(log K + log² T)** steps. No
spectrum, bound on K, or true trajectory is supplied. A constant
number of scalar outputs is immediate. For more, run separately with a
charged output index and take the maximum bound. The method works
without borrowing anything. The same input or any initial dirty bank
can be present throughout.

**The stated encoding does not cross C-Wall 2.** A single bit of the
unchanged S5 task has a mode of rank T. Even collecting all corrections
to the ordinary wires before summation leaves 2^Ω(√T) nonzero terms in
the remaining expansion. A different calculation can sometimes collapse
the whole sum, as a simple streaming example below demonstrates. Stop
enumerating these terms. The [goal](GLOBAL_CONSISTENCY_GOAL.md) stays
active.

The [cut result](GLOBAL_OVERLAP.md) and
[CatOS's crossing argument](../../../../_refactor/handoffs/CATOS-20261226002359.md) found through the graph
motivated checking multiple constraints together. The [probe study](GLOBAL_PROBE.md)
required a proposal consistent across every independent challenge.
Here individual terms can have either sign. Only the sum must agree.

## 1 · A global identity with a way to find its terms

Take the [uniform unrolling](GLOBAL_TABLEAU.md) of a fixed deterministic
multitape machine with a supplied step bound T at least the input
length. Use initial input gates, a head flag and symbol bits at each
potential cell, masked read trees, the fixed transition table, writes
and moves, freezing the result after halting. Number gates in time and
topological order. These polynomially many gates are indexable with
O(log T) bits, regenerating input constants by scans. Boolean gates
reduce to affine combinations and AND. For m wires introduce copies w
and use binary arithmetic throughout the equations

    v_i = b_i(x) + (A v)_i + vᵀ B_i w + e_i
    w_i = v_i + f_i.

A is strictly lower triangular and B_i uses only indices smaller than i
on both axes. The matrices can encode several products per gate. The
output sign is F(e,f) = (−1)^(uᵀv), for example with u selecting the
last wire. Errors e,f are formal variables. In particular, the physical
dirty tape is never assumed to be a uniformly chosen error string.

For fixed x the map from (v,w) to (e,f) is a bijection by forward
substitution. Define the normalized coefficient at label (λ,μ) as
the average of F times (−1)^(λᵀe+μᵀf) over all errors. Summing a
character over a bit yields zero for a nonzero coefficient on that bit.
Consequently the sum of all coefficients is F(0,0), and summing the
squares gives the average of F², exactly 1. Set

    B = Σ_i λ_i B_i,      d = u + (I+A)ᵀλ + μ,      r = rank₂ B.

In the substituted sum the exponent is λᵀb + dᵀv + μᵀw + vᵀB w.
Summing first over v keeps precisely Bw=d. Summing over that affine
set gives zero unless μ annihilates the kernel of B. Thus the label is
active precisely when

    B z = d,       Bᵀ y = μ

have solutions. Its coefficient is **(−1)^(λᵀb+μᵀz) 2^(−r)** for any
such z. Neither rank nor support depends on the constants b.

**Generate the label by choosing the witnesses first.** For arbitrary
binary y,z solve

    (I+A)ᵀλ + Bᵀy + Bz = u,       μ = Bᵀy.

Although B depends on λ, this is unit upper triangular and linear in λ.
Each term from B_i affects only earlier coordinates. Reverse substitution
gives exactly one label. Conversely every witness of an active label
returns it. The entire preimage of that label is an affine space of
codimension 2r since the two witness equations involve separate unknowns.
Its fraction of the cube is the **square** of the coefficient. This
also explains why omitting rare terms or counting duplicates can break
the result. Sign and multiplicity carry different information.

## 2 · Deterministic search without a table

For h from 0 to m hit every nonempty affine subspace of codimension at
most 2h in L=2m bits. At h=0 take the zero point. Otherwise let k be the
least positive integer with

    2^k > (L−1)(2^(2h)−1).

If k≥L enumerate points directly. Otherwise enumerate pairs a,b' in
the binary field of order 2^k. For j from 0 to L−1 use the bit

    t_j = b' · coordinates(a^j)

in a polynomial basis, with a⁰=1. Split t into y,z. To meet s≤2h
independent binary equations, the s rows act on the powers as s
polynomials of degree below L. Each of their 2^s−1 nonempty binary
sums is a nonzero polynomial with at most L−1 roots. Some a avoids all
these roots. The evaluated vectors are independent over the binary
field of two elements, so varying b' gives every desired right side.
This is a hitting argument. Uniform samples from this shorter list
need not have the correct multiplicities.

At threshold h, for each seed regenerate the label and its rank. Keep
r≤h only at the first seed representing that label. Test this by
regenerating each earlier seed and comparing one coordinate at a time.
Maintain integers

    E = Σ 2^(2h−2r),        S = Σ (−1)^(λᵀb+μᵀz) 2^(h−r).

E≤2^(2h), and absolute partial sums of S are bounded by E termwise.
If E equals 2^(2h), all active labels have been included by the squared
mass identity. S must then equal ±2^h. Return its sign.
Otherwise discard the totals and increase h. The first success is the
maximum active rank H. Missing a label strictly decreases E, while
duplicate rejection is essential to the test.

### Uniform accounting

- Generate field arithmetic with k=O(h+log T) bits. Find an irreducible
  monic polynomial of degree k by enumeration and trial division by
  monic polynomials through degree floor(k/2). Existence also follows
  by taking the roots of X^(2^k)−X in a splitting field. They form a
  field of 2^k distinct roots. Elements of smaller degree lie in the
  union of the roots of X^(2^i)−X through i=floor(k/2), fewer than
  2^k in all. Regenerate each power by modular multiplication.
- For fixed y,z the triangular system is (I+N)λ=u. Each N entry is a
  scan of gate data and generated bits. Regenerate λ_i from paths
  of lengths 0 through m−1 in the strict triangular matrix N. Bisect
  lengths and loop through middle indices, retaining parity and one
  product bit per frame. Use O(log² T) bits. Query μ and B similarly
  by summing their defining entries. No array of m values is needed.
- Compute r via the [weighted-minor determinant](GLOBAL_TABLEAU.md#deterministic-rank-with-no-free-elimination-table)
  with entry queries. It uses O(log² m) additional bits by coefficient
  bisection. The path, rank, label and seed routines nest a constant
  number of stacks. Their times multiply, each bounded by
  2^O(h+log² T). Input scans and head returns, suspended indices,
  polynomial gate generation, sign computation, duplicate scans,
  field search, failed thresholds and counter resets all fit this
  bound. Work bits total O(H+log² T), including exact precision.
- K≤4^H by squared mass. Conversely for any active label choose
  q=ceil(log₂ K) directions on the error cube. A random such list
  fails to separate this label from some other one with probability
  at most (K−1)2^(−q)<1. For a separating list, average F times its
  chosen character over all 2^q combinations of the directions.
  Orthogonality leaves just that coefficient, an integer multiple of
  2^(−q). Hence H≤q. This argument bounds H and requires no direction
  advice in the search.
- The unconditional [Williams simulation](https://arxiv.org/abs/2502.17779)
  is the general comparison at O(√(T log T)) space. One can cap the
  search at that scale and resort to direct simulation within that
  space bound. A fixed power saving from this procedure needs a
  corresponding bound on H. At H=0 only affine elimination remains.
  Evaluating a small-support instance can still cost much more time
  than ordinary forward execution. A clean evaluator already realizes
  the stated upper bound with exact external restoration.

## 3 · A one-bit obstruction across encodings

Fix A, the B_i and u independently of x, and allow b to be any
affine map of the input. Each active term as a function of x is a
constant times a single character. The Walsh support of F(0,0) as a
function of x therefore has size at most K, even if terms coincide or
cancel. For the single output sign (−1)^(x·y) on two n-bit vectors,
the coefficient at (a,b') is (−1)^(a·b') 2^(−n). Summing first over x
forces y=a. Thus **every such encoding** needs K≥4^n and H≥n.
Interleave input pairs and a streaming machine uses linear time and
one running parity plus finite control. This obstruction survives
reorganizing the circuit with arbitrary extra gates under the stated
input rule. It disappears if the simulator can already generate
input-dependent matrix entries. For example, substitute x_j as the
linear coefficient on y_j and regenerate it by rereading x. Charge
the scanner. The ordinary running parity is cheaper still.

For a positive control let many products share one right operand and
use a single XOR of products at the output. B has one occupied column.
H≤1 regardless of their number. A direct XOR followed by one AND
also works and uses constant data. A low value alone gives no reason
to prefer this method.

## 4 · The actual last write on balanced S5

Use the [immutable transition](../moonshot_core/core_wall2_harness.py)
for w sweeps of w cells, T=w². Number visits from 1. Introduce initial
input gates for the tape and the one-hot identity head Q₀. Each
visit reads wire j_t for the most recent value of that column, creates
a 120-component head block Q_t and appends the new bit b'_t. A wire
for an unchanged cell is simply referenced again. Suppress error terms
and denote the v-side of wire j_t by b_t. In direction d_t use

    Q_t = P₀ Q_(t−1) + w_{j_t} D Q_(t−1),     D = P₀ + P₁
    b'_t = b_t + l_(d_t) Q_t.

Here P_i acts on columns by the permutation p ↦ p g_i. The row l is
the actual nonlinear flip predicate on one-hot heads. The copy
w_{j_t} belongs to the duplicated circuit, separate from width w.
Take b'_T as the requested bit.

Write h_t for λ on Q_t and τ_t for λ on b'_t. Column j_t of B is
D_tᵀ h_t on rows Q_(t−1). These columns are all distinct in position
and their row blocks are disjoint, so rank counts nonzero columns.
The witness generator propagates backwards by

    h_t = P_{z_{j_(t+1)}}ᵀ h_(t+1) + τ_t l_(d_t)ᵀ
    μ_{j_t} = y_{Q_(t−1)}ᵀ D_tᵀ h_t.

The first term uses visit t+1 and is absent at t=T. The coefficient
on the incoming tape wire is τ_t + μ_{j_t}. On the final sweep τ is
zero except for τ_T=1. Thus each h_t there is a right translate of
the final predicate l. The contrast D_tᵀh_t compares l(p g₀ s) and
l(p g₁ s) for a suffix s. Both predicates have 120 distinct right
translates as checked for every permutation in the replay and in the
[earlier probe study](GLOBAL_PROBE.md#6--immutable-s5-without-added-taps).
The contrast cannot vanish, even when the suffix changes direction.
**Every active rank is at least w**, so K≥4^w.

In fact choose μ only on j_T, equal to one there. This is realized
by y zero outside the last contrast and a unit on a differing index
inside it. Then the incoming tape coefficient at the last step is
zero. Every earlier τ is zero, every h is again a right translate
and **H=T**. Every T-bit choice of selector values z is possible.
Two different strings change a coefficient of the preceding head
(including Q₀) at their latest difference. There are 2^T such labels,
each of rank T. Their total is the uniform average of the sign of
the last chosen letter XOR the final flip after reading these free
letters. Indeed λᵀb is the flip pulled back to the identity head
and μᵀz is exactly the last letter. This family alone is independent
of the input. The remaining labels matter.

### Try summing entire classes before listing anything

Sum over all λ for fixed μ. Orthogonality sets e=0, so the grouped
values are exactly the Walsh coefficients of G(f)=F(0,f). Only
the T copy errors on the old tape bits matter. With the actual input
held fixed, replace these errors by the letters z_t=b_t+f_{j_t}.
This change of variables is triangular and bijective. At column c_t,

    b_t = x_{c_t} + Σ_{i<t, c_i=c_t} l_(d_i) Q_i.

Using μ_t as shorthand for μ_{j_t}, the grouped coefficient equals
the average over free letters of a sign with exponent

    x_{c_T} + Σ_t μ_t x_{c_t} + Σ_t μ_t z_t
      + Σ_i ( [c_i=c_T] + Σ_{t>i, c_t=c_i} μ_t ) l_(d_i) Q_i.

Thus for a given mask it is a product of weighted 120-state transitions
summed over final heads. For each state sum the two outgoing choices
with their indicated signs and factor 1/2. Suffix parities can be
recomputed by scans. Exact integer numerators can be T+O(1) bits.
For the **final sign** the whole identity can instead be computed
modulo 3, where 2 is invertible and the two possible answers remain
distinct. A supplied mask still costs T bits unless regenerated.
With a mask query procedure, add its workspace to O(log T) bits
for indices, fixed-size residues and input travel. Charge O(T²)
mask probes per coefficient plus scans and generation. Arbitrary
modular zeros must be accounted for when claiming sparsity.

**Even this regrouping leaves exponentially many nonzero terms,
including modulo 3.** Fix the errors before the last sweep. Its
incoming tape and head are fixed. Each cell is read once, so specifying
its letter simply requires adding a fixed old bit to the error.
The output is the old last bit plus the flip of the final head.
In either direction every group element is reachable by a word of
length 13, as checked by iterating the set of endpoints. Hence a
prefix of any length at least 13 can steer the current head to identity.
Use all remaining letters for repeated blocks as follows.

Let A=(01), B=(02)(13), C=(AB)²=(01)(23). For each direction the
following words multiply on the right by A^x or B^x. X means 1+x.

| Sweep | A^x | B^x | Letters in A^x B^y A^x B^y |
| --- | --- | --- | ---: |
| Left to right | xxxxx | 00001X1X0 | 28 |
| Right to left | 0x0x0x | 01X11x0 | 26 |

These identities use the literal generators and hold for all 120
starting heads. The block gives C^(xy). C has order two and both
predicates give 0 at identity and 1 at C. For w≥13 use
n=floor((w−13)/block length) blocks and put all extra letters in
the prefix. This is an **affine restriction of the error variables**
on which the sign is a fixed sign times (−1)^(x·y) on n pairs of
new variables. Affine substitution takes one character into one
signed character and cannot increase support. All 4^n coefficients
on the restriction are nonzero over the rationals and remain nonzero
modulo every odd prime, by the explicit formula in section 3.

A halting deterministic machine on a fixed read-only input with s bits
of complete working state including heads and control has at most
2^O(s) distinct configurations. It cannot repeat one. Explicitly
listing the nonzero grouped terms needs 2^Ω(w) steps and hence Ω(w)
space even if each contribution is a single residue. The rolling
[direct baseline](TEMPORAL_REUSE.md) computes the *whole* output in
w+O(log w) bits and w² cell visits. This rules out both enumerations
here. It leaves symbolic summation and other input-dependent changes
of representation open. It is no lower bound on evaluation of G at a
point by arbitrary means.

## 5 · Replay and limits

[Code](global_modes.py) · [Receipt](global_modes.json).
Run `python3 -B -W error global_modes.py --check` here. The frozen
prefix before the decision has SHA-256
`a6ef0d3d28e8ec34a32b5ea5ea2b726461add48d97f28fa4bc210579c2fbfc8d`.

| Audit | Result |
| --- | --- |
| 4,096 truth-table pairs × four inputs | 16,384 direct answers matched |
| Circuits with H=0,1,2,3 | 256, 1,024, 1,792, 1,024 |
| Absolute values substituted for signs | 15,872 wrong values |
| Highest nonzero rank layer removed where H>0 | 11,264 wrong values |
| Dense five-wire controls | H=3 for all 16 masks, eight inputs each |
| Two independent products then one shared right operand | 16 then 4 active labels |
| Three-bit loan, both signs and all seeds | 672 restored, all 672 fail without inverse |
| S5 on both registered trials plus widths 17 and 33 | 14 complete forward outputs matched, rank-T witnesses checked |

The finite audit stores arrays for a full Walsh transform, solves
ranks by elimination and compares the complete label map, preimage
counts and sampled supports at each threshold. It reuses the zero-
constant transform under the sign twist for every input. It checks
a duplicated term by excess mass. The four-column, two-row test
forces the field method on all 256 matrices even though the search
itself would fall back to full enumeration there. The eight- and
ten-coordinate tests also exercise compressed images.
For the accumulator test on n pairs
use a register modulo 2^(n+2) with three arbitrary low bits and n−1
clean high bits. Save the three initial bits, accumulate the 4^n
signed contributions, read the change ±2^n, subtract in reverse.
This costs the whole register, snapshot, O(n) loop and addressing
bits, parity scratch, output and two passes through the terms, with
input scans. A clean parity calculation wins. No random seed is
credited as free storage.

On S5 the verification code uses the true letters solely to test
the sign of a witness against the direct result. Neither those
letters nor the complete output of the oracle are construction
inputs. The small-array replay checks the algebra. The space bound
is a separate uniform argument, with no claim of a new core solver,
wall crossing or measurement of interpreter memory.
