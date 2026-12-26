# From a loss forecast to a receiver

Research-Gate: diagnostic derivation for Experiment 32.

[Trial](PLAN.md) · [Receiver](receiver.py) · [Simulator](simulator.py) · [Independent implementation](independent.py)

## What the geometry buys

The sender starts with a diary of dimension 2 and one half of a Bell pair.
The two together span an interior of dimension 4. Bob has the other half.
A public isometry T takes an interior basis k to an interior basis e and
an emitted bit x. Each step can use a different T. The proof needs neither
randomness nor a favored basis. The geometry is the order in which wires
separate from a cut of bounded dimension. The **entries** of the gates
determine what to do with the wires.

Let W have survivor strings as rows and pairs (a,k) as columns, where
a labels a possible diary basis input. Initially

    W[j, (a,k)] = δ(k, 2a+j) / √2.

There are only eight columns, however many emissions Bob gets. Suppose
W = Q R, with Q an isometry from a small coordinate space onto a space
containing the survivor support. On the next emission form

    B[(i,x), (a,e)] = Σ_k R[i,(a,k)] T[e,x,k].
    B = Q_step R_next.
    W_next = (Q ⊗ I₂) Q_step R_next.

This proves the recurrence by induction. Bob physically applies Q_step†
to his retained coordinates and the arriving bit. He never acts on a, k,
e or a hidden purification. The first two bits can be retained directly
with Bob's initial half. Every further step folds 16 rows to 8. The last
step absorbs a terminal unitary. Taking the ordinary left Schmidt vectors
instead of QR yields exactly the same support guarantee.

For logical dimension d and cut dimension h the retained dimension is
at most dh. For a stream of binary emissions, factorization costs
O(n (dh)³) arithmetic with O((dh)²) live numerical scratch for a gate
and its carry, in addition to the public code and any saved program.
This implementation saves the program. Increasing h can erase the benefit.
This is no lower bound on memory for an approximate task. Full rank dh
at a particular cut forces dh dimensions only for an isometric retention
of the entire occupied support at that cut. A decoder that needs fewer
distinctions might exploit a different sufficient statistic.

## Why the receiver is physical

Write A for the product of the prefix contractions with identities on
later bits, including the terminal unitary. A†A ≤ I. On the code support
there is no loss in exact arithmetic. For any input, including one
encoded with different gates, the receiver implements

    D(ρ) = Tr_syndrome(A ρ A†) + Tr[(I − A†A) ρ] I₂/2.

The second term is a positive-effect measurement followed by state
preparation. The sum is completely positive and trace preserving. For
an entangled input its coefficient is a matrix on the reference, computed
by linear extension. The simulator never divides by a success probability.

Each 8 by 16 row isometry can be completed to a 16 by 16 unitary on four
available wires. Test one output bit and continue on success. On failure
discard the remaining input and return a maximally mixed qubit. Sequential
first-failure probabilities telescope to the missing weight above. This
implementation needs at most one persistent classical failure flag and
a mixed-state preparation on failure. A fair classical bit with a reset
output suffices. Receiver hardware synthesis and fault tolerance are
outside this simulation. The matrix counts are charges in the specified
isometry model, never elementary two-qubit gate counts.

The small-panel verifier explicitly constructs the partial trace. To check
coherence it applies this same linear map separately to each unlabelled
block of the reference density operator. Those blocks need not individually
be physical states. Separate unknown pure inputs test actual states. For a
long stream, the verifier interleaves emissions and prefix contractions.
All subsequent sender operations act on disjoint wires from each earlier
receiver operation. Moving them past one another and tracing the hidden
output gives the identical reduced channel. The verifier holds both sides
for that calculation. Only the fixed local matrices are Bob's program.

## How close can recovery get?

At the last fold let W[s,(a,e)] be the compressed code. A unitary D
takes s to output bit a and unused syndrome f. Its normalized Bell overlap
with an untouched reference is

    Z[f,e] = Σ_{a,s} D[(a,f),s] W[s,(a,e)].
    F = ‖Z‖²_F / 4.

For a fixed unit-Frobenius environment amplitude G, maximize the real
inner product of G with Z. The unitary polar factor of
(I₂ ⊗ G) W† achieves it by the singular-value decomposition. For fixed D,
take G = Z / ‖Z‖. Start at G = I₄/2. One step gives a polar decoder.
More steps need not prove optimality. The iteration cap and tolerances
are fixed in the plan.

Independently, trace each radiation wire immediately in a Kraus sum.
The normalized joint reference and hidden state L satisfies
W†W = 2 Lᵀ. Its positive square root supplies an equivalent compressed
code up to a receiver isometry. The verifier derives the whole decoded
channel on that representative. The squared overlap with the particular
product I₂/2 ⊗ Tr_reference(L) used in the earlier QCH test is another
benchmark. Fixing that marginal does not optimize the environment amplitude.

For an independent upper bound form v_e[a,s] = W[s,(a,e)] and
C = Σ_e v_e v_e† / 4. For any trace-preserving decoder with Kraus
operators K_f take J = Σ_f vec(K_f*) vec(K_f*)†. Then

    J ≥ 0,   Tr_output J = I₈,   F = Tr(C J).
    I₂ ⊗ Y ≥ C    implies    F ≤ Tr Y.

The last line follows by taking the trace against J. From the achieved
decoder take the Hermitian part of Tr_output(C J) and shift it upward
by any negative constraint eigenvalue's magnitude plus 1e−12. Report
the smaller of the resulting trace and one. This tests arbitrary decoder
channels on the accessible support, including those with more Kraus
operators. The estimate is numerical, without interval arithmetic.
Only the four-qubit [integer proof](DIARY.md) claims exact equality.
