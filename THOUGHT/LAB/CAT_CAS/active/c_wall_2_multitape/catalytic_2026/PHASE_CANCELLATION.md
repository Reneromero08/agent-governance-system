# Wall 3 · When every triple passes and the full readout fails

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B phase_cap_checks.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, global constraints on a finite readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite peeled shifts and a proof audit
Research-Gate: diagnostic finite observations and mathematical checks

[Raúl's phase question](../../riemann_holtz_2612/PHASE_BALANCE.md) led to a second question in turns 19–21. If every local view is consistent, does a single global readout exist? Here the measurement is projection onto a few shift slots. The decisive observable is a parity relation on all the slots together. This gives an analogy with phase cancellation. No analytic number theory enters the proof.

## What the code actually establishes

Fix m inputs x, arbitrary dirty r of width s and t=m+1 fixed linear shifts A_j. Require XOR_j f_j(r XOR A_j x) = AND(x) for **every** x,r. A query can XOR a shift into r, read into the output and undo the shift. We count logical dirty width. The host solver, polynomial storage, clean implementation cost and recursive schedule are outside that number.

[Independent replay](phase_cap_checks.py) needs only Python's standard library.

| Case | Result | Scope |
|---|---|---|
| m=4, s=8 | All ten triples pass. Rank 1100 in 1280 unknowns. A 404-row contradiction. | One five-shift family over GF(16). |
| m=5, s=13 | All 262,144 input/tape pairs pass, including restoration. | Six readouts with 604 monomials. |
| m=6, s=17 | Consistent rank 1008 in 1680 unknowns, 2240 equations. | Seven shifts. |
| m=8, s=30 | Consistent rank 5168 in 9702 unknowns, 18480 equations. | Nine shifts. The earlier 12320 count omitted identically zero constraints. |

The last two tests reconstruct a readout from the cap columns. Each term takes a degree-at-most-two polynomial of the first block and one linear coordinate from each remaining block. Share coefficients under permutations of the latter blocks. For m=8 allow the fourth coordinate at most once. Expand each block into its tape and input parts. For each number of input parts enumerate ordered choices directly, reducing parity, and test every multiset of remaining basis vectors. Symmetry covers permutations. The first block needs only test vectors of weight ≤2, since a degree-two Boolean polynomial is determined by those values. Back-substitution and a check against every row certify existence in this finite model, even for the 30-bit case where Gemini sampled tapes.

For the negative case use shifts (0,0),(1,0),(0,1),(1,1),(2,4) acting by scalar multiplication over GF(16) with modulus X⁴+X+1. A triple passes if its two differences generate the whole eight-bit space. The dual check adds 404 equations. Every unknown truth-table entry appears evenly while x=1111 occurs oddly. Thus 0=1 regardless of Boolean degree. This recovers turns 51 and 54–55 and refutes the proposed triple obstruction in turn 50. It gives no universal exclusion of width eight.

## Reconcile with the existing record

- [Neon’s December 14 result](../../../../_refactor/handoffs/NEON-20261214152004.md) and the [existing Lean proof](../../birth_of_a_compass/self_expanding_compass/learning_to_compose_proofs/Thirteen.lean) precede the transcript. The [cap certificate](ThirteenCap.lean) is a distinct implementation. Lean 4.35.0 accepted its native_decide check. The independent subset transform tests the actual arrays. The theorem checks a Boolean identity, leaving optimality separate. The supplied Part 2 verifier finds a 6-dimensional subkernel with 45 words of weight four and 18 of weight six for Neon's example. Matching an enumerator alone does not prove code equivalence.
- The [I6 census](I6_GLUING_STRIKE.md) and [DeepSeek plane law](m5_plane_law/REPORT.md) are the comparison sets for turns 19–21. Replaying the supplied Part 1 verifier against the existing files gave 55/41 on 96 tuples, 30/34 on 64 held-out planes and 3/3 on six validation planes (obstructed/remaining). Use the two manifests under m5_plane_law with the prefix m5_ expected by the verifier. These are historical comparisons. The supplied A–E checks covered 44 multisets, seven anchors and a 2976-term m=7 witness. Random changes of basis in D/E and the tested alternating families in H do not certify an exhaustive classification. The general rank-saturation lift, descent, 3m−3 bound and exact minima in turns 19, 29–31 remain outside this verification.
- Turns 25–28, 33 and 56–58 mix constructions with random trials. The supplied scripts reproduced the m=3 rank 208 control, 36,036 scalar triple-compatible tuples at m=4, zero successes in 25 random width-eight and 20 width-nine trials, and ten sampled completions with 104 forbidden words each. The reported 14 completions, three width-ten trials, two stacking failures and a universal rank law do not follow from those runs. The [known width-ten witness](I6_GLUING_STRIKE.md) is the relevant positive control. The m=5 search's best 644 and 1396 violations concern its sampled families only.
- The [tree ledger](../moonshot_core/TREE_LEDGER.md) already records the 2m floor. Given I5, every nonzero zero-sum word of support h has rank ≤h−2. Support two fails. Support three would force three equal nonzero vectors with nonzero sum. Deleting three positions must therefore be injective, so m²−s ≤ m(m−2). This proof applies in the stated model.
- The script in turns 47–49 returns log₂(m+2)/m for its volume statistic. For the actual count, choose h slots and h−1 independent ordered vectors, with the last forced by zero sum. Exactly these words violate I5. Subtract Σ_h binom(m+1,h) ∏_{j=0}^{h−2}(2^m−2^j), h=2…m+1, from 2^(m²). The remaining count A includes zero. For m=3…12 we independently get m²−log₂ A ≤ 2 **total bits**. That ceiling applies only to counting admissible words without using closure of the subspace.

## The construction that still needs a proof

The Lucas construction of turn 21 has a direct explanation. Put c=ceil(log₂(m+1)), M=2^c−1. Sum products assigning M distinguishable registers to coordinates with quotas 2^(c−1),…,1. Sum over every shift in the c-cube. A surviving term must use every shift coordinate. If any quota is reduced by taking tape parts, the smallest reduced quota has positive remainder below its original power of two. It overlaps a bit of an unchanged smaller quota. The multinomial is even. The unreduced quotas add without carries, leaving just AND. For m<M set each surplus input to one and its register to a different omitted shift. Each omitted summand then has a zero factor. Thus m+1 queries at mc bits follow, extending the [hypercube construction](../../birth_of_a_compass/neon_compass_aids/knowability_bridge/HYPERCUBE_CATALYTIC_LAW_REPORT.md).

For the proposed improvement a Cartesian product of caps is a cap. A line through distinct points projects onto a genuine line in some differing block. But avoiding triples does not construct the required Boolean functions. Turn 27 explicitly leaves this step open. Turn 58 and the paper silently promote it.

There is a separate rounding error. For k=ceil(log₁₆(m+1)), the listed width is (m−2)c+6k. Savings are 2c−6k. At m=16 that is 82 bits instead of the stated 78 and the Lucas baseline of 80. This refutes the given derivation. A different construction might attain 78. A conditional additive saving still grows like half a logarithm up to a bounded rounding term. Proving uniform solvability for these cap labels is the missing step. No recursive speedup, clean-space improvement or change to a complexity Wall is claimed.

## A count behind the triple experiment

[Source decisions](../../riemann_holtz_2612/PHASE_HISTORY.md) · [independent census](phase_triples.py)

Exchange 51 counted ordered extensions of the triangle (0,0), (1,0), (0,1)
in the affine plane over a field of order q in characteristic two. All ten
triples must be noncollinear. The following count explains why the earlier
unsuccessful search could not support a local impossibility argument.

1. The three sides cover 3q−3 points. There are N=q²−3q+3 choices of fourth point (a,b).
2. For those four points the six lines cover 6q−8 points before accounting for intersections of opposite sides. Each vertex was counted three times. Each nonparallel opposite pair subtracts one more duplicate. Those intersections are distinct since any two pairs involve adjacent sides.
3. If p opposite pairs are parallel, there are q²−6q+11−p choices for the fifth point. The parallel conditions are a=1, b=1 and a=b. Each occurs for q−1 permitted fourth points. Count them separately even where all three hold.

The exact ordered total is (q²−3q+3)(q²−6q+11)−3(q−1).
The independent test constructs the forbidden lines as sets and counts
their complements. Running `python3 -B phase_triples.py` gives 12, 1,140,
36,036 and 784,740 at q=4,8,16,32. The final case extends the archived
table. These are five-slot local tests. Only q=16 here also has m=4 and
t=m+1. The 404-row contradiction above shows why passing those ten tests
still leaves a global question.
