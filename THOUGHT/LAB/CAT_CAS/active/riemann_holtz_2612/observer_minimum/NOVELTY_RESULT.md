# New information can mark time without being necessary for survival

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B novelty.py --verify && python3 -B novelty_check.py && python3 -B novelty_view.py
Research-Gate: diagnostic foundational theory, three rounds complete, stopped

[Goal](GOAL.md) · [Frozen plan](NOVELTY.md) · [Interactive comparison](novelty.html) · [Ledger](novelty.json) · [Simulation](novelty.py) · [Independent checks](novelty_check.py)

**Result.** The original quantum message survived even when we made
every new outcome certain, keeping the later laws and the final
recovery unchanged. This is a general obstruction to requiring fresh
randomness for exact preservation under the assumptions below. The
strong premise that survival needs the randomness failed.

**What did emerge.** When a law preserves every distinction already
available and adds a fresh independent record, its complete action
identifies an inherited algebra and a commuting algebra for the new
record. Composing the laws orders these additions in time. The
construction requires growth. It does not choose spatial distances,
neighbors or a unique set of classical outcomes.

**What we supplied.** The input to discovery is the linear evolution
of density matrices. There are no observer labels, measured histories,
physical site lists, distinguished codewords or given input splits.
We grant the analyst complete access to the law. We assume exact
recovery of an arbitrary unknown quantum input, including its
entanglement with a reference. We use a closed step first, then
explicitly allow open channels and growing dimension to make the
premise possible. A channel can represent randomness consumed from an
environment. The output cannot certify creation from nothing in the
complete universe.

## 1 · Never repeating is not enough

A three-level step with phases 2π times 0, √2 and √3 produced 64
distinct rays from a pure equal-weight launch. Their span had dimension
three. The scalar control had one ray. No elapsed time produced mixed
state entropy. Irrationality even rules out any exact future repeat
for the first launch. A pure superposition can give random outcomes
in a chosen measurement. That is a different source of distinctions
and no such measurement was given.

A fresh record in this test requires two or more mutually orthogonal
alternatives for the same pure input, with positive probabilities
independent of the old state. We count the entropy of their spectrum.
An analyst does not get to call arbitrary Kraus labels physical events.
In particular, degenerate weights do not pick a preferred outcome basis.

### How the test finds the old information

For a channel E with Kraus operators K_i, exact left inversion on every
input requires K_i† K_j = c_ij I. To see necessity, follow E by the
claimed recovery with operators R_a. Each R_a K_i must be proportional
to I because their joint channel is identity, whose Choi matrix has
rank one. Sum over a using trace preservation. Diagonalizing c gives

    E(ρ) = Σ_i p_i V_i ρ V_i†,       V_i† V_j = δ_ij I.

The V_i are isometries into mutually orthogonal ranges. Their adjoints
give a recovery on the occupied support. Equivalently there is a
unitary identification W onto that support under which

    E(ρ) = W (τ ⊗ ρ) W†,       τ = diag(p).

This is the reversible-channel characterization in [Nayak and Sen,
Theorem 2.1](https://arxiv.org/pdf/quant-ph/0605041). We extract the
operators by diagonalizing the channel's Choi matrix and check the
overlaps on the entire input. A reversible step from dimension d needs
at least d times rank(τ) output dimensions. At constant finite dimension
the rank is one. Exact preservation of the full input leaves no room
for additional independent records.

| Controls, each on a two- and three-level input | Entire input recoverable? | Fresh bits per step |
|---|---|---:|
| Isometry into doubled space | Yes | 0 |
| Replace everything by a fair mixture | No | Fails preservation |
| Dephase in a basis | No | Fails preservation |
| Generic channel with two amplitudes, both tested frames | No | Fails preservation |
| Reversible expansion, 1/2 and 1/2 | Yes | 1 |
| Reversible expansion, 1/4 and 3/4 | Yes | 0.811278 |

The last two are deliberately constructed positive controls, not
discoveries of a source. Two amplitudes do not suffice by themselves.
The generic controls leak input information to the complementary output.
The independent script checks this using unequal eigenvalues of one
environment outcome effect. No frequency claim for all generic laws.

## 2 · Did the system need the new distinction?

**The direct test.** Set D = E(I). On its support define

    π(A) = D^(−1/2) E(A) D^(−1/2) = W (I ⊗ A) W†.

This is a basis-independent embedding of the entire old observable
algebra. The operators commuting with all of it on the occupied
support are W (B ⊗ I) W† for arbitrary record operators B. This is
the new part under the all-input preservation criterion. Every full
reset of that part to a state σ changes τ to σ and leaves the old
observables intact. The calculations verified this equality and the
entanglement fidelity, including off-diagonal logical matrix units.

We used one physical map with a useful competing interpretation.
With probability p leave a qubit alone and set a flag to zero.
Otherwise flip it by X and set the flag to one. Scramble the entire
four-dimensional output before discovery. For exposition, in the
original flag coordinates the fixed recovery undoes the conditional
flip and discards the flag. Discovery reconstructed the same recovery
on the full support directly from E.

| Intervention | p = 1/2 | p = 1/4 |
|---|---:|---:|
| No change, entanglement fidelity | 1 | 1 |
| Fix only the new factor to either pure alternative | 1 | 1 |
| Fix it to either tested coherent superposition | 1 | 1 |
| Set the apparent flag to zero and leave the flip in place | 1/2 | 1/4 |

Why does erasing the flag hurt? In those coordinates π(X) = I ⊗ X
and π(Z) = Z ⊗ Z. Erasing just the first coordinate also changes
the observable carrying the old Z information. The remaining qubit
undergoes the mixture p ρ + (1−p) XρX, whose entanglement fidelity
is p. The visible flag is necessary for that particular way of
undoing a flip that still occurs. That does not show that generating
random flips was necessary for preserving the input. A description
that fixes the actual disruptive event while demanding new evidence
of it needs a physical reason to privilege that event and split.

### Why the knockout generalizes

Let F be *all* unchanged later operations including the final
recovery. Suppose F E is the identity on the message. For any density
matrix σ supported within the fresh state τ there is some ε > 0 with
τ ≥ ε σ. Thus E is a convex mixture containing the channel
E_σ(ρ) = W(σ ⊗ ρ)W† with positive weight. The identity channel is
extreme. Its rank-one Choi matrix cannot be a nontrivial positive
mixture of distinct channel outputs. Consequently F E_σ is itself
identity. This includes coherent superpositions of branches.

For any finite sequence of such replacements the original composite
contains the modified composite with positive weight, by expansion
of the mixtures, even when the subsequent steps vary. The same
conclusion holds for every finite horizon. It does not require
access to the state during recovery. This is an intervention on a
candidate mechanism in a counterfactual experiment, not a claim that
the closed system can freely rewrite its own laws. At infinite horizon
no assertion is made about probability of a chosen infinite branch.

The result holds more generally for substitute trace-preserving
channels with Choi support contained in that of the original step.
It makes no such promise for an erasure that changes old observables,
an output outside the support, a survival threshold short of perfect
recovery, an unmodeled environment retaining memory across steps,
or a separate task requiring the new outcome itself. Under correlated
environmental dynamics the maps on the observed system may not compose
as autonomous channels.

## 3 · A temporal structure and its ambiguity

We doubled the dimension four times, from 2 to 4 to 8 to 16 to 32.
Each channel had to preserve the entire previous input, even combinations
that never arose from the original launch. Only the scrambled maps were
passed to reconstruction. Every earlier algebra was transported by π.
Each one-step relative commutant was a full two-level matrix algebra
of vector-space dimension four. The full nested algebra dimensions
were 4, 16, 64, 256, 1024. The reconstructed fresh algebras commute
across steps and with the inherited message. We checked that the
composite map identifies the same old algebra as the iterated embeddings.

| Fixed outcomes | Occupied record dimension | Fair entropy, bits | Biased entropy, bits | Original qubit fidelity |
|---|---:|---:|---:|---:|
| None | 16 | 4 | 3.245112 | 1 |
| Any one of the four | 8 | 3 | 2.433834 | 1 |
| All four | 1 | 0 | 0 | 1 |

Each removal keeps the output dimensions unchanged. We replaced the
selected step by one of its recovered isometries and verified both the
same chain of inverses and the same end-to-end recovery. We did not
recover a removed random value. That value was never generated.
[Try the interventions](novelty.html).

For ranks r_t, full preservation demands D_n ≥ D_0 ∏ r_t. Entropy
increases by S(τ_t) per such step. Retaining at least h fresh bits each
tick implies D_n ≥ D_0 2^(nh). A finite autonomous system cannot keep
all previous distinctions and sustain this demand indefinitely. A
supply of mixed records can alternatively reflect correlations with
untracked partners. Direct dimension growth is only one model of the
cost. Letting old distinctions disappear changes the survival question.

### Same outputs, different histories

The ordered embeddings are identified when the complete individual laws
are known. Given only the original input and the resulting sequence of
output states, even for every original input, the intermediate laws need
not be identified. Here is an exact counterexample.

In coordinates reconstructed after step two the joint state is
τ ⊗ τ ⊗ ρ. The two words 01 and 10 have identical weight p(1−p).
Apply a Hadamard rotation in just their span after step two, leaving
00 and 11 fixed. It preserves the whole density matrix for every ρ
and either schedule. It maps one product word to an entangled vector.
Alternatively swap the two records. In either case the same subsequent
laws now give the same complete trajectory from every original input
and the identical end-to-end channel.

The two modified step-two laws do differ on arbitrary intermediate
inputs. We transported Z of the first record and computed its squared
Hilbert–Schmidt distance from the original inherited algebra at that
step. The rotation gives 6 and the swap 8, with unnormalized matrix
trace. Those nonzero distances verify that even the intermediate
assignment of parts changes. With equal weights any basis change on
the new factor preserves a single step. With unequal weights its two
eigenlines are distinguished, yet the joint ambiguity still arises.

The structure we can defend is an ordered inclusion of information
when the intermediate dynamics themselves are specified. A sequence
of time steps was already assumed. The laws do not imply a spatial
network, number of spatial dimensions, or a unique classical branching
tree. The temporal order of record factors cannot be recovered from
the endpoint alone.

## Lab connections and stop

The graph pointed to [Compass Study 247's novelty detector](../../birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_primon247_novelty_detector_and_rewire_audit.py)
and its [board card](../../../../_refactor/handoffs/NEON-20261215000600.md).
A previously unrecognized response profile is different from a new
physical alternative. [Study 289](../../birth_of_a_compass/automorphic_instruments/one_digit/STUDY289.md)
varies instrument precision while holding the signal fixed. That
distinction motivates checking whether the knockout changes the old
observable. The [parent census](SELECTION_RESULT.md) concerns recycling
under a fixed unitary. The present all-input channel test changes the
resource model explicitly.

Frozen at `fbefc6f13`. Two orientations 78531 and 78532, separately
mixed channel amplitudes, tolerance 1e-8. Main run about 1.2 seconds
and 83 MiB peak resident memory. The checker uses complementary effects,
matrix units, direct probability products and small coordinate matrices.
Ledger SHA-256 `5f3450edc98fa69fc73518c8053a43fa66ec4c6e393f8ec678010e2e3f2c8eb3`.

**Stopped at 3/3.** This rules out a need for branch randomness in
perfect preservation with the stated interventions. It leaves open
whether a system must create a particular new distinction to meet a
changing demand, learn, reproduce or survive a disturbance whose
physical occurrence it cannot remove. OFF-FRAME for a complexity crossing.
