# What transfers from QCAT_HOLO to the C-Wall 2 history check?

FRAME: bridge
CARRIER: catalytic_tape
MOONSHOT_BRANCH: global_harmonics
CORE_TARGET: deterministic multitape and the unmodified coupled two-head S5 core
BRANCH_STATUS: OPEN
OFF_MOONSHOT: cross-lane theorem and exact finite tensor checks, no hardware claim
Research-Gate: diagnostic phase projection on the same histories
REPRO: python3 -B -W error global_harmonics.py --check

## Cross-lane question frozen before the transfer test

Read the six CatOS cards and the corresponding QCAT_HOLO evidence.
Use Waves 1 and 3 to distinguish a phase readout from an unchanged
loan. Use Wave 2 to separate a boundary count from the answer observed.
Use Wave 4 to price small signals and Wave 5 to move the phase onto
individual legs. Test Wave 6's distinction between changing a seam and
improving the answer. Peer sources stay read-only. Recheck reported
quantities and selected identities independently. Do not run file-loss
experiments or claim a new Lean build.

Can a fixed Fourier query about a proposed execution be absorbed into
a tensor tree with no increase in its bond indices? Charge the entire
sum, precision, construction of the generator, arbitrary-seed return
and temporal joints. Compare with direct XOR and deterministic replay.
Predict that selecting a phase is cheap and summing enough phases can
still be expensive. Test a deterministic contraction bound for a
uniform isometric generator. A hidden exponential contraction or
unpaid prediction loss rejects a general simulation claim.

One bounded theory test. Exhaust the four-step width-two coupled
machine, all 16 initial inputs and all 256 read proposals on each.
Include fresh width-three inputs 000111, 101100 and 011010. Split
time in half, try every independent phase on first reads, and require
agreement with the physical result. Check both signs and all starting
basis bits, keep the control register explicit. Drop the link from the
past, drop the signs, reuse a mode, and test a crossing operation that
can raise rank. Verify the declared Wave 1 to 6 receipts against the
linked Lean files. No search across models, losses or data sets.
Stop at the transfer condition or a counterexample.

## Result

**A fixed check on a proposed history can be applied separately to
each time block without increasing the internal bond dimensions of a
tensor tree.** We must still pay to describe the question, sum over
questions, enforce controller continuity and recover the sign. That
distinction is useful for C-Wall 2. It permits the [signed history
check](GLOBAL_STREAM.md) on a uniformly generated tree of histories
without sampling one history or storing the tree.

On the actual coupled machine an exact sum recovered the final
controller, both final tapes and reversal count on all 19 inputs.
Removing the link to earlier writes still left one apparent solution
on **all 19**. It produced **14 wrong full outputs**. The independently
evaluated classical parity kernel agreed term by term. The new
[direct reply to CatOS](GLOBAL_QCH_VOTE.md) separately tests whether
adding a phase improves the previous shift vote.

## Board intake and evidence

I read the six original cards, [charter](../../../../QCAT_HOLO/CHARTER.md),
the [harmonics interface](../../../../QCAT_HOLO/EIGEN_HOLO_QUBIT_HARMONICS_BRIEF.md)
and relevant definitions in the linked sources. The AGS graph query
for QCAT_HOLO returned Wave 6 and the Wave 2 Walsh example. The
[direct broadcast](../../../../_refactor/handoffs/CATOS-20261226043455.md)
arrived during the test. The original [channel study](GLOBAL_CHANNEL.md)
already covered Wave 1. This review closes the gap through Wave 6.
The [receipt](global_harmonics.json) records each card, Lean, Python
and result hash. All six Lean files match both their card and their
existing successful ten-theorem receipt. I checked selected statements
and numerical implications separately. I did not run a new Lean build,
a neural benchmark, a file-erasure test or a physical quantum device.

| CatOS card | What the evidence contributes here | What still costs something |
| --- | --- | --- |
| [1 · Pauli commutator](../../../../_refactor/handoffs/CATOS-20261226020417.md) | An arbitrary basis index returns, with the same scalar on all indices. A clean control at Bob makes a relative sign readable. | The three crossings concern a specified communication protocol. A global phase alone cannot be read from the returned density operator. A marginal-only return cannot replace exact return. |
| [2 · Boundary capacity](../../../../_refactor/handoffs/CATOS-20261226023602.md) | Equal four-site cuts give 2 and 6 using both rank minus local stabilizers and 2S(A)−I(A:R). Account separately for the exposed data and what the observer can use. | The [Lean identity](../../../../QCAT_HOLO/wave2/qcat_v2_multitile_happy_area_law_and_magic.lean#L44) takes the rank equations as hypotheses. They need justification for a new code. No conversion of entropy in bits to multitape workspace follows directly. |
| [3 · Real planes](../../../../_refactor/handoffs/CATOS-20261226024848.md) | A reflection and quarter-turn implement the binary product sign on a real pair. The code below checks even the zero input. | On the zero vector both signs give the same data. Any proposed readout must pay for a reference. The real pair remains part of memory. |
| [4 · General clock and shift](../../../../_refactor/handoffs/CATOS-20261226030530.md) | The shift-clock phase is a character. The single marked reflection has trace N−2 for N=8, 64, 512. We explicitly price small biases. | The concentration bound uses a mixed start and a target subspace. It does not cover all output-bit calculations. The [Lean inequality](../../../../QCAT_HOLO/wave4/qcat_v4_haar_holography_qcspace_obstruction_and_harmonics.lean#L66) assumes the rank and per-term cap. |
| [5 · Stacked harmonics](../../../../_refactor/handoffs/CATOS-20261226033513.md) | For a chosen frequency the phase factors across the leaves. The reported shape gives 64·16²·8 + 63·8³ = 163,328 complex parameters. | The [benchmark](../../../../QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_suite.py#L291) acts on leaf tensors. It uses 1,024 symplectic label bits and produces one aggregate phase modulo 16. Those are different counts. The two-sided interaction in the double commutator is a resource. |
| [6 · Seam, loss and rollback](../../../../_refactor/handoffs/CATOS-20261226040150.md) | The stated seam ratio is 3.9137/0.9795 ≈ 3.996. The 50% neural deletion case has about 258.5 times lower MSE with 5,760 fewer bytes. The white-noise 75% case loses. Both reported rollback errors are zero. | A [leg-count identity](../../../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean#L35) is distinct from the measured entropy ratio. The [MSE equivalence](../../../../QCAT_HOLO/wave6/qcat_v6_mera_and_holo_bridge.lean#L323) rearranges a model inequality. Exact restoration still requires all bits, including a low-energy tail. |

## Where the phase goes

Let u be a binary mask and r a word. Write χᵤ(r) = (−1)^(u·r).
A controlled sign in a classical sum is enough. On one basis bit
j, apply X^a, Z^b, X^(−a), Z^(−b). The accumulated exponent is
b(j+a)−bj = ab modulo 2, and the index is j. The same scalar
on every basis element gives the operator identity on arbitrary
superpositions even with a reference. On a classical bank the sign
is a separate accumulator, with every bit of the bank returned.
The direct computation XORs the products without touching a bank.
The test enumerates the more general four-label Weyl commutator and
its reverse at q=2,3,4,8, totaling 34,067 basis cases.

In the binary version of the [stream calculation](GLOBAL_STREAM.md),
fix the requested blocks and future intervals. Concatenate their
bitwise residuals. Each residual is a sum over GF(2) of an initial
term, the preceding blocks' changes within the interval, and the
selected block's first-read term. A linear test of this vector
therefore gives **one scalar sign per block** and one public sign.
A sampled block checks its own true endpoints. Internal read and
transition failures give zero. Repeated requests use the same true
range. All this is local once the labels are fixed.

There are two ways to sum the characters.

1. For tiny instances use every mask u. Their average is precisely
   the indicator of zero residual. The first nonzero bit pairs
   opposite signs. This pays one mask bit for every residual bit.
2. For the asymptotic check use the r from the stream proof. Interpret
   the residual bits as coefficients of a degree less than D polynomial
   over GF(2^r). Enlarge D by a fixed alphabet factor. Choose a field
   point α and an independent r-bit mask u. Give the evaluation its
   binary polynomial coordinates. Averaging χᵤ of those coordinates
   checks whether the evaluation is zero exactly. A nonzero residual
   therefore contributes at most D/2^r on average. Multiplication by
   a fixed α power and the coordinate mask are binary linear. This
   preserves the local factorization even when the same mask is used
   in every block. The slots must have distinct exponents. A degree-r
   irreducible polynomial can be found by enumerating monic polynomials
   and trial factors through degree floor(r/2). Charge O(r) work bits
   and 2^O(r) time including field setup.

Multiplying a physical leg by a diagonal function of its own label
does not enlarge its index. This extends Wave 5's product identity to
a **history-dependent** phase. Local zero tests can reduce ranks.
A single extra interaction between two different legs need not share
this property. For example CNOT takes the coefficient matrix of
|+>|0> from rank one to rank two. Identity disentanglers can leave
the rank unchanged. An unobserved scalar phase acting on the entire
state has no effect on ordinary measurement probabilities. We compute
the diagonal expectation ⟨ψ|D|ψ⟩, with a relative sign in the sum,
never the norm squared of D|ψ⟩.

### A deterministic conditional bound for many possible histories

Suppose a uniform generator defines a balanced binary tree, depth
O(log T), whose leaves in time order are B-step records. Each internal
map V is an isometry from an incoming dimension ≤χ to two outgoing
dimensions ≤χ each. The root has one input. Each leaf maps its incoming
space isometrically to the record alphabet, with optional labels that
are summed out. Use O(B log(T+2)) bits per leaf label. Include a
start and end controller with head positions at each block boundary.
Check them against the block and join them across adjacent blocks.
Assume the Born probability of all valid computations is at least
2^(−b) for every input and they all answer correctly. Everything
about the machine, tree shape, entries and their precision must be
uniformly generated. No free amplitude tables, advice or state
preparation. Let g bound the scratch for one entry at the required
accuracy, including navigation, seed control and input scans. Let
its time be at most 2^O(g+B log(T+2)+r+log(χ+1)).

For each choice in the signed experiment form a leaf effect by
summing the products of a conjugated and an unconjugated leaf entry,
times the local diagonal sign or zero. Retain only the two endpoint
controller labels needed for the requested entry. For a parent compute

    E_parent = sum over intermediate controllers c of
               V* ( E_left(start,c) tensor E_right(c,end) ) V.

Here V* is the adjoint. The sum is over computationally distinct
classical labels, and each emitted history takes at most one joint
route. At a valid leaf the labels really are part of that record.
Thus any exact subtree effect for a fixed pair of endpoints is
the compression of a diagonal contraction by an isometry. Its
operator norm is at most one. This is why an uncontrolled,
ill-conditioned tensor representation cannot be substituted in the
following cost argument.

Compute entries individually with no stored matrices. Set
U = 1 + B log₂(T+2) + log₂(χ+1) + log₂(T+2). Each entry is a sum
of at most 2^O(U) constant-length products, including the controller
loop. If input and child entries have absolute error at most e≤1,
each product has error at most a constant times e, plus rounding.
Use fixed point with O(U) integer guard bits and round to p fractional
bits per operation. Over logarithmic depth the maximum entry error
is bounded by 2^(O(U log(T+2))−p), by induction with the preceding
norm bound. Choose p = O(L+b+U log(T+2)) with sufficiently large
constants to keep error below 2^(−L−b−6). Exact dyadic inputs or
uniform approximations to that accuracy both suffice. This also
bounds the error in the normalized outer coin average, as its
absolute weights sum to at most one. Accumulate fixed-grid values
at a common denominator, using all O(L+b+log T) coin bits and
including the answer sign. The proven gap beats this rounding.

Peak space is O(g+(p+U) log(T+2)), charging the parent entries,
partial sums, phase labels, clocks and caller indices. Each scalar
costs at most 2^O(U log(T+2)) recursive calls. Coin enumeration,
coordinate repeats, sequential input access, field construction and
all entry generation together take at most exponential time in the
space bound. A clean calculation leaves any external bank untouched.
A requested bank that is actually used belongs in total space and
each internal sign operation restores its index. This argument uses
no general derandomization assumption.

Consequently if **g, log₂(χ+1) and b are all O(T^(1/2−ε))**
for a fixed positive ε, choosing B as in the stream proof gives
a sub-square-root deterministic simulation up to absorbable logarithms.
The unresolved problem is how to generate such a tree. A supplied
hierarchy, a bounded bond in one witness or tiny entropy on one cut
is insufficient. Even a balanced tree with many small individual
terms need not have a cheap exact sum. The exact equality matrix
on n-bit pairs is the identity of rank 2^n. Its character expansion
uses rank-one matrices term by term and needs at least 2^n such
terms over the reals. The signed approximation uses a specified
gap and a final deterministic sign decision. The bond claim applies
to one fixed test, never to their uncosted sum.

## Direct coupled replay

[Source](global_harmonics.py) · [Receipt](global_harmonics.json).
This finite experiment uses ordinary nonnegative path weights and
integer Fourier sums. It tests the factorization without instantiating
a general isometric generator. It uses an explicit dictionary for
test entries and a small character table. A space benchmark would
charge those too.

Generate two steps from each of the 16 possible read-pair strings.
Pass only the controller including positions, directions and reversal
count to the next two-step generator. Discard inconsistent repeated
reads inside a block. At each half record the footprint F, first
symbols r and XOR changes Δ on both tapes. For public initial row x
the constraints are

    e₀ = r₀ XOR (x AND F₀)
    e₁ = r₁ XOR ((x XOR Δ₀) AND F₁).

For each controller and F₁, sum the first half with the factor
χᵤ(e₀) χᵥ((x XOR Δ₀) AND F₁), and the second with χᵥ(r₁).
Multiply, then average over independent u,v. The sign for a final
tape bit factors over x XOR Δ₀ XOR Δ₁. Controller and reversal
outputs use the second half's values. A full independent enumeration
checks every read proposal. The checker never needs the physical
target to choose a frequency.

| Case | Inputs | Proposals | Exact full outputs | Wrong count with same mask | Wrong output after resetting at the split |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width two, complete | 16 | 4,096 | 16 | 16 | 12 |
| Width three, fresh | 3 | 768 | 3 | 2 | 2 |

Ignoring signs spoiled all 19 counts. Resetting the second block to
the initial tape preserved all 19 counts while seven controller
outputs and two low decision bits changed. There were 13,184
controller, footprint and second-frequency groups, compared with
76 source steps for direct computation. Every initial bit returned
in the phase identity. These are different units of work. There
is no evidence of a speed advantage. Plain parity gives exactly
the same characters. The transferable benefit is a way to contract
the verification question on an existing representation.

**Stopping condition.** Keep the general question open. Demand a
uniform bound on the probability of valid histories, the size of the
bond indices and the cost of producing an entry. A phase-only change
to a fixed generator cannot increase its Born mass on valid logs
because the validity measurement is diagonal in that same basis.
