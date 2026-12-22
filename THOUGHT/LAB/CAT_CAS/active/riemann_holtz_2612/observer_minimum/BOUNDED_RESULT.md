# Limited bandwidth forces unequal distances and leaves the neighbors free

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B bounded_records.py --verify && python3 -B bounded_check.py && python3 -B bounded_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, lane closed

[Frozen plan](BOUNDED_RECORDS.md) · [Compare distances](bounded.html) · [Data](bounded_records.json) · [Channel test](bounded_records.py) · [Independent arithmetic](bounded_check.py) · [Goal](GOAL.md)

**Finding.** A uniform limit on the size of an error message can force
some pairs to be more distinguishable than others. No pair was singled
out by the cost. At the same bandwidth and fidelity, the system can
make any chosen pair closer or farther by changing the encoding. Even
the number of distinct distances changes. The result establishes a
constraint on communication and gives no intrinsic spatial neighborhood.

**Where the exact series ends.** The [UNAVOIDABLE result](UNAVOIDABLE_RESULT.md)
proved a simplex for its minimum records. The general
[Knill–Laflamme condition](https://arxiv.org/abs/quant-ph/9604034)
allows off-diagonal overlaps between original errors. Diagonalizing the
overlap matrix changes the error basis. The stronger assertion that every
physical error must have its own orthogonal record would be incorrect.
That earlier series is closed. No exact or cyclic survival experiment
was run here.

## 1 · What every successful strategy must do

Each step carries an unknown 16-level quantum message. A source applies
one of N trace-orthogonal unitaries U_i and sends a b-level state ρ_i
to accompany the damaged message. This models a single use of an open
channel with an error-dependent record. The source knows the change.
The receiver knows the law and has an arbitrary joint decoder but no
label, feedback, memory, shared key or pre-shared entanglement. There is
no spatial graph, site layout or preferred pair. The two resource roles
of data and signal are assumed. A fixed joint rotation can conceal them
without affecting any bound. This is not a derivation of those roles.

For each error require squared fidelity F_i with the original maximally
entangled state of message and inaccessible reference. Score the full
output. At the receiver, before recovery and without the reference,
the conditional states are I/16 ⊗ ρ_i. Consequently their trace
distances are exactly D_ij = ‖ρ_i − ρ_j‖₁/2. We never use the orthogonal
reference-assisted input states as the reported geometry.

| N errors | b levels | log₂ b | Fixed signal F | Attained F per error | Certified minimum spread | Observed spread |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 6 | 2.585 | 0.125 | 0.750000 | > 0.00729328 | 0.057191 |
| 12 | 10 | 3.322 | 0.083333 | 0.833333 | > 0.00231003 | 0.020204 |
| 16 held out | 14 | 3.807 | 0.0625 | 0.875000 | > 0.00096979 | 0.010257 |

Spread is the largest minus the smallest distance over distinct errors.
The certificate applies to **every** strategy meeting F_i ≥ b/N − 10⁻¹⁰
for every i. This is deliberately close to the optimum. The evidence
does not give a general result far below that threshold. The observed
columns summarize witnesses, never a fitted threshold.

### Reduction of a general decoder to a bound on the signal

Let q = 16, Φ be the normalized Bell projector and R the decoder.
Pull the Bell test back through the decoder to obtain the positive
operator W = (id ⊗ R*)(Φ). Compress W onto each orthogonal vector
|Φ_i⟩ = (I ⊗ U_i)|Φ⟩ in the reference and damaged message. This gives
positive operators M_i on the signal. They obey

    F_i = tr(M_i ρ_i)
    Σ_i M_i ≤ tr_reference,message W = I_b.

The last equality follows from tr_reference Φ = I_q/q and R* being
unital. The compression is an argument about the score. No reference
access or specific measurement is imposed on the decoder. Thus Σ F_i
≤ b and the worst case is at most b/N. With one fixed signal it is at
most 1/N, achieved by guessing uniformly. Also D_ij ≥ 2p−1 for
p = b/N − 10⁻¹⁰, since M_i accepts i with probability at least p and
accepts j with probability at most 1−p. No duplicate records can
explain the unequal distances.

### A quantitative obstruction to flat distances

The following argument permits mixed signals and slack. It uses the
idea of a [complementary frame](https://arxiv.org/abs/1903.06721)
and derives the numerical bounds directly.

1. Set δ = 10⁻¹⁰ and e = Nδ. Let λ_i and v_i be the top eigenvalue
   and a unit top eigenvector of M_i. Each λ_i ≥ p. The sum of
   tr(M_i) − F_i and the trace of unused measurement capacity is
   b − Σ F_i ≤ e. Hence λ_i(1−⟨v_i|ρ_i|v_i⟩) ≤ e, by expanding in
   the eigenbasis. The trace distance to the pure v_i is at most
   √(e/p), by convexity and the pure-state distance formula.
2. Put S = Σ λ_i v_i v_i†. Then S ≤ I and tr(I−S) ≤ e, so S ≥
   (1−e)I. The columns f_i = S^(−1/2)√λ_i v_i form a matrix F with
   FF† = I. Their squared norms a_i obey p ≤ a_i ≤ A =
   [b−(N−1)p]/(1−e) < 1. The normalized columns u_i lie within
   trace distance R₀ = √(e/p) + 1/√(1−e) − 1 of the original ρ_i.
   Indeed, the sine of the angle to v_i is bounded by the change
   under S^(−1/2), whose output norm on v_i is at least one.
3. I−F†F is a projection of rank **two**. Factor it as the Gram
   matrix of columns √(1−a_i) w_i with w_i unit vectors in complex
   dimension two. Then Σ (1−a_i) w_i w_i† = I₂. Set
   H_ij = |⟨w_i,w_j⟩|². As the Gram matrix of two-by-two Hermitian
   projectors, H has real rank at most four. Its diagonal is one.
   For any i, the weighted off-diagonal mean in row i is
   a_i/(1+a_i) ≤ 1/2.
4. Let c be the smallest off-diagonal H_ij. The flat matrix
   (1−c)I + c J, with J all ones, has minimum eigenvalue ≥ 1/2.
   On at least N−4 orthonormal null directions of H the difference
   from this matrix therefore has norm ≥ 1/2 each. Its Frobenius
   norm is at least √(N−4)/2. Its diagonal vanishes, so the range
   of off-diagonal H_ij is at least L = √[(N−4)/(N(N−1))]/2.
5. For distinct i,j, |⟨u_i,u_j⟩|² = (1/a_i−1)(1/a_j−1) H_ij.
   Put l = 1/A−1 and h = 1/p−1. The squared overlap range is at
   least l² L − (h²−l²). Squared pure-state distances have the
   same range. Passing to distances costs at most a factor of two.
   Moving both endpoints back to mixed states costs at most 2R₀
   per pair. Thus the original spread is at least

       [l² L − (h²−l²)]/2 − 4R₀.

The [integer and rational check](bounded_check.py) bounds the square
roots outward before testing 0.0005. The reason this works is the
two-dimensional shortfall in signal capacity. The proof uses only
trace orthogonality of errors, so changing which such family is used
cannot impose a preferred pair through this bound.

## 2 · Recovery works, but adjacency can be reassigned

The witnesses use a two-row matrix with columns √(2/N) w_i. Use
repeated orthogonal pairs, or take half the pairs in a second basis
rotated by 45 degrees. Complete the rows to a unitary. The remaining b
rows give F. Every column has squared norm b/N. Send its normalized
pure state. Apply the channel with Kraus operators U_j† ⊗ ⟨f_j|.
Completeness follows from FF† = I. The correct inverse contributes b/N
to Bell fidelity and every wrong inverse contributes zero by trace
orthogonality. The implementation checks the full Kraus operators and
a separate mixture of corrected message channels for each error.

For N = 16, all 120 unordered pairs are accounted for below.

| Same error family, different responses | Distance × number of pairs |
|---|---|
| One basis | 0.989743 × 56, 1 × 64 |
| Two bases | 0.989743 × 24, 0.994885 × 64, 1 × 32 |
| Swap record assignments 1 and 2 | Same counts as one basis, different pairs |
| Relaxed communication, matched fidelity | 0.866667 × 120 |

Error 0 is closer to 2 than 1 in the first assignment. Swapping the
signal columns for 1 and 2 reverses this while keeping the physical
errors and their inverse labels fixed. The same construction permits
**any permutation** of the signal columns. No particular pair is
forced to be a neighbor. Distances satisfy every triangle inequality,
as expected for trace distance. That property is inherited from the
choice of distinguishability measure. A spectral or spatial dimension
cannot be inferred from the complement rank.

## 3 · What makes the effect disappear?

**Remove the cap.** Give the source N levels. Use a classical noisy
label with probability b/N on the true error and equal remaining
probability on all others. Correct by the received label. Every F_i
is still b/N. All pair distances now equal (b−1)/(N−1). Unequal
distances become optional. No perfect-preservation run is needed.

**Destroy entanglement and retain only classical basis information.**
The errors are L diag(sign_i) R with common random unitaries L and R.
Dephase the reference correlations in the matching basis so the input
is a classical mixture of labeled R†|x⟩. The signs cannot change
these projectors. Undo the common bases and randomly reverse the
16 labels with probability 1−b/N. The correct-label probability is
b/N with one constant record, so all distances vanish. This is a
weaker task. It does not achieve the quantum target on a dephased input.

**Keep phase sensitivity with separable probes.** Use a classical label
and an unentangled pure state. With probability 1/17 sample a uniform
basis state. Otherwise use equal amplitudes and independent phases
from {1, i, −1, −i}. Average pure-state overlap with its own target
for each error. For each effective Kraus matrix K the phase average is

    (|tr K|² + Σ_{a≠b} |K_ab|²) / q².

Adding the basis contribution and summing the Kraus terms gives
(1 + q F_i)/(q+1), the [average fidelity relation](https://arxiv.org/abs/quant-ph/0205035).
The code evaluates both terms independently. Requiring the matched
threshold (1 + q p)/(q+1) therefore gives the **same** obstruction
without an entangled probe. Destroying entanglement alone is insufficient
to explain the loss of geometry. The first knockout also erased the
need to carry phase information.

**Charge shared coordination.** If a fresh common random permutation
of the assignment is free at both ends, the receiver can hold a classical
copy of the key. Its joint record states are block diagonal in that key.
The distance of any pair becomes the mean over all distinct ordered
pairs, 0.995214 at N = 16, with unchanged fidelity. This would spend
log₂(N!) shared random bits of entropy per use for uniform permutations,
plus key storage. A fixed published permutation does not do this. The
no-free-key condition is essential to the specified resource accounting.

## Decision and limits

The plan was committed at `70d831fab`. Both checks passed at all
three sizes without tuning. The numerical replay uses shuffled error
labels, independent basis rotations and a held-out final size. The
independent implementation checks the Walsh signs, witness overlaps,
all pair counts and triangles, arithmetic bounds and control predictions.
The [viewer](bounded.html) displays those data without fitting a layout.

The measured geometry is a **packing constraint**. The price contains
no pairwise metric, yet finite signal capacity and a demanding recovery
target prevent flat distances. The witnesses and permutation argument
show why that does not select physical locality. This tests one step
with a supplied conditional noise source, not indefinite survival or
a propagation law. Local computation, decoder construction and energy
are unrestricted. Only the transmitted signal is capped.

**3/3 complete. Emergent-space lane closed here.** No further tuning,
exact-series variants or hardware claim. OFF-FRAME for a complexity crossing.
