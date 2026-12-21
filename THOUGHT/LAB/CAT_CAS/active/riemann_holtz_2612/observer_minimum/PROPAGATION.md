# The same tetrahedron sends a bit to different receivers

FRAME: calibration
CARRIER: software_orbit
REPRO: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B propagation.py --verify && python3 -B propagation_view.py
Research-Gate: diagnostic finite response law and a counterexample to pair-only routing

[Try both states](propagation.html) · [Frozen test](PROPAGATION_PLAN.md) · [Original geometry](ENTANGLEMENT.md) · [Standing goal](ENTANGLEMENT_GOAL.md) · [Ledger](propagation.json)

**Yes, conditionally.** With equal interactions the original distance
map predicted the entire signed response to a local bit. On 128 fresh
states the strongest receiver was correct for all 896 senders. Choosing
the nearest point missed every untied case. A strongly anticorrelated
receiver can read the bit by reversing its sign.

When one mode couples more strongly, two states with exactly the same
pair data can send the strongest signal to different receivers. The
missing quantity is the sign and strength of a three-mode correlation.
Including it restored the response law across every tested size and time.

No positions, adjacency, length scale or inferred distances entered
the simulator. The inputs include the mode split, a total-spin-zero
preparation, the write and read operations, time and a law of motion.
Every pair interacts directly. We measured **where a bit is readable**
at a given time. There is no finite travel front or inferred speed of
light here. OFF-FRAME for a complexity crossing. This is a numerical
quantum model, with no physical transmission experiment.

## A counterexample you can inspect

Take four polarization modes A, B, C and D. A couples twice as strongly
to each of the others as they do to each other. B sends the bit. Every
pair has correlation −1/3, so all six distances are √(8/3). Even
complete tomography of any pair is identical between the two states.

| At t = π/2 | A | C | D | Best receiver |
|---|---:|---:|---:|---|
| Equal interaction, either state | −0.3333 | −0.3333 | −0.3333 | Tie |
| A distinguished, original | 0 | +0.4999 | −0.8142 | D |
| A distinguished, conjugate | 0 | −0.8142 | +0.4999 | C |

Each number is half the difference in the receiver's Z expectation
between the two messages. Its magnitude is the total variation distance
between the two binary output distributions. With equal priors the best
one-read decoding probability is (1 + |D|)/2. The winning receiver
therefore gets about 90.7% correct. No communication is possible at
time zero through this readout. The [full 16-dimensional check](propagation_check.py)
independently builds the two Hamiltonians from Pauli matrices and evolves
the density operators.

### Why one additional sign suffices for four modes

This is a deduction after the frozen test. A pure four-mode singlet has
equal amplitudes on complementary balanced words. Write them as a, b, c
on 0011, 0101, 0110 and their complements. Rotation by π about X gives
complement symmetry. The collective raising operator requires a+b+c=0.
Normalization gives 2(|a|²+|b|²+|c|²)=1.

The three pair correlations from A are 4|a|²−1, 4|b|²−1 and 4|c|²−1
in an appropriate order. The map therefore fixes the side lengths of
the closed triangle formed by the complex amplitudes. Reflection
conjugates the amplitudes and flips its oriented area. Direct evaluation
gives χ = ⟨X_A Z_B Y_C⟩ = 4 Im(c* a) with A the low bit. Squaring and
using the triangle relation gives

    χ² = (1 − C_AB² − C_AC² − C_AD²) / 2.

The [view builder](propagation_view.py) checks this for every row and
triple in all 161 four-mode original states including the regular control.
The remaining freedom for a nondegenerate triangle, apart from global
phase, is one orientation sign. It is a property of the quantum
amplitudes. It need not correspond to a spatial mirror reflection.
For the regular example choose (a,b,c) = (1,ω,ω²)/√6, ω = exp(2πi/3).
Then |χ| = 1/√3. No one-sign claim is made for larger systems.

## What was predicted

Let J be the sum of the local spins S_i = σ_i/2. We use dimensionless
units. Let |s⟩ be a singlet and C_ij = ⟨Z_i Z_j⟩ = 1 − d_ij²/2.
The sender applies (I + i b Z_i)/√2 for an equiprobable sign b.
The sign is encoded locally, without conditioning on a measurement.
We simulate both alternatives. The receiver measures only Z_j.

With H₀ = J²/2, |s⟩ has energy zero and Z_i|s⟩ has total spin one
and energy one. This follows from commuting the components of J
through Z_i on a singlet. Thus the evolved state is
(|s⟩ + i b exp(−it) Z_i|s⟩)/√2. The response is exactly

    D_ji(t) = sin(t) C_ij = sin(t) (1 − d_ij²/2).

This is a prediction from a static map and a known clock, without
fitting a time series. It is also a direct formula in the correlations.
It provides no evidence that embedding the map adds predictive power.
Different receivers have the same time dependence, including the same
zero crossings. The ordering of strengths follows |C|, not distance
alone sorted from nearest to farthest.

### Change the dynamics and leave the state alone

Set H_k = H₀ + K with K = S_k · J. The distinguished mode is an
extra input to the law, with no list of its neighbors. This doubles
its exchange couplings up to an irrelevant constant. Every singlet
remains stationary. In the spin-one sector the spin of the remaining
modes can be 1/2 or 3/2. From 2K = J² + S_k² − (J−S_k)² the two K
eigenvalues are 1 and −1/2. Hence the two energies are 2 and 1/2.

Write A = exp(−2it), B = exp(−it/2), and T_ji = ⟨s|Z_j K Z_i|s⟩.
Interpolating the exponential on these two eigenvalues gives

    D_ji(t) = −Im( ((A+2B) C_ij + 2(A−B) T_ji) / 3 ).

For distinct i,j,k, commuting J through Z_i and using rotational
symmetry gives T_ji = i χ_ijk, where χ_ijk = ⟨X_i Z_j Y_k⟩.
When i or j equals k, T_ji = C_ij. For i = j different from k,
T_ii = −C_ik. These expressions also reproduce the sender response.

Complex conjugation preserves every two-site matrix of a singlet.
It negates χ because Y is imaginary. On each matched pair the term
without χ predicts their mean. If the true responses are m ± δ, every
common prediction p has mean squared error (p−m)² + δ². Thus even
the best possible pair-only predictor has an irreducible error when
δ is nonzero. The additional correlation can be computed on the input,
independently of evolution. Its measurement would require extra copies
and joint records. We make no claim about the experimental cost.

## Prospective verification

The [plan](PROPAGATION_PLAN.md) was committed as `4fd689f01` before
execution. We reused 512 pure states from the previous study and
generated 32 fresh states at each size. Each had a matched conjugate.
All sender and receiver indices are explicit. The marked tests used
every choice of k. Ranking excludes the sender and includes the marked
mode as a possible receiver. The ranking time is π/2. A lead of at most
10⁻⁹ is a tie. Choices within a state are related observations, not
independent trials.

| Fresh modes | Uniform prediction correct | Winner changed with law | Winner changed with conjugation at fixed marked law |
|---:|---:|---:|---:|
| 4 | 128/128 | 216/384 | 276/384 |
| 6 | 192/192 | 583/960 | 819/960 |
| 8 | 256/256 | 1,207/1,792 | 1,614/1,792 |
| 10 | 320/320 | 2,012/2,880 | 2,761/2,880 |
| All | 896/896 | 4,018/6,016 | 5,470/6,016 |

The nearest-point rule had 0 hits in 895 strict fresh comparisons and
one tie. In the original sample the uniform rule matched 3,575 of
3,575 strict choices with nine ties. Changing the law switched 15,895
of 24,031 strict choices with 33 ties. Conjugation switched 21,729 of
24,060 with four ties.

| Fresh modes | Uniform response RMS | Error with only the common mean | Minimum pair-only error under marked law |
|---:|---:|---:|---:|
| 4 | .522 | .401 | .244 |
| 6 | .332 | .265 | .195 |
| 8 | .212 | .157 | .122 |
| 10 | .145 | .093 | .072 |

Root mean squares use signed off-site responses at π/2. The mean-only
prediction is −sin(t)/(N−1), forced by zero total spin. The last
column includes all k, including k = sender where the ambiguity
vanishes. The uniform distance law and the marked law with χ matched
direct evolution to within 10⁻⁹ at 0, π/6, π/2 and π.

## Can a separable state still transmit?

Yes. Dephasing in Z preserves every Z distance. It makes both phase
messages identical before evolution. Zero response here is a failure
to encode the bit. A different local operation discards the sender
and replaces it with the Z eigenstate b. Now the message is readable
at the sender even after dephasing.

For the original singlet, the remaining modes carry an effective
spin 1/2 paired with the sender. For a pure singlet its multiplicity
state factors from this spin pair. Tracing out the sender leaves
that spin maximally mixed. Equal coupling implements a partial swap
between it and the new sender with swap probability sin²(t/2).
The projection of Z_j onto the partner spin has coefficient −C_ij,
as seen by correlating with the original sender. The resulting
off-site response is −C_ij sin²(t/2), confirmed independently by
summing the two discarded-bit branches.

After dephasing, replacement still sends a signal. In the regular
example each remote response at π/2 is 0.30556 versus 0.16667 before
dephasing. The Z distances are identical. This shows that initial
entanglement is unnecessary for transmission in this interacting model.
The subsequent evolution is allowed to create entanglement.

## Replay and boundary

Run the commands at the top from this directory with Python and NumPy.
The [simulator](propagation_model.py) builds exchange matrices from
bit permutations in fixed magnetization sectors and evolves both writes.
It never receives a predicted distance matrix. The [audit](propagation.py)
compares predictions, reconstructs pair marginals, checks conservation,
and tests cyclic relabeling on two states per size for every marked law.
The ledger stores source hashes, rounded pair and ordered-triple data
(i < j < k, extend by antisymmetry), actual winners at π/2, sample
traces, and summaries. Winners use zero-based indices, with −1 for a
tie. The demonstration uses A = 0, B = 1. Display values are rounded
after checks. The first export stopped on an indexing error in the
dephased sender summary. Correcting that index left the protocol and
dynamics unchanged. The complete export and independent replay passed.

**Next falsifier.** Can the signed three-mode data predict a response
when two independently marked modes split the spin-one sector further?
First search for states agreeing on every measurement of up to three
modes but giving different responses. That tests whether the required
order of the correlations grows with the dynamics.
