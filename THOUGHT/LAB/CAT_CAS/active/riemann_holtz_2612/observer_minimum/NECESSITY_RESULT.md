# Necessary feedback picks a line in the binary model, but its copies last only one tick

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B necessity.py --verify && python3 -B necessity_check.py && python3 -B necessity_view.py
Research-Gate: diagnostic theory, three rounds complete, stopped

[Contract](NECESSITY.md) · [Interactive comparison](necessity.html) · [Ledger](necessity.json) · [Calculation](necessity.py) · [Independent check](necessity_check.py) · [History](GOAL.md)

**What survived.** Among all 5,040 ways of labeling an eight-cycle
with three bits up to a shift of origin, 72 had feedback that would
break on removing any cross-link. All 72 give the same unweighted
shape, A ↔ B ↔ C up to renaming. They give two different patterns of
link strength. Each allows two other roles to read a source bit
independently in two of twelve starting contexts. None preserves both
copies and the source for two consecutive ticks.

**What this establishes.** Structural necessity can constrain a
description. The line follows from the binary alphabet, three roles,
a single eight-cycle and the deletion rule. The dynamics alone did
not select those roles, an observer, a spatial metric or even a unique
set of weighted interactions. A record can be useful in a loop and
still be fragile as an independently readable copy.

## What came from the Lab and the knowledge graph

The AGS graph at e131b9e8 had a pending Codebase Memory refresh.
The research query for Quantum Darwinism returned no hit. The graph
documentation query returned three leads, verified against their
files. Direct Lab searches added the audit, semiotic and Compass links.

* [Q3's fragment calculation](../../../../FORMULA/baselines/v1/questions/critical_q03_1720/q3_why_generalize/q03_phase3_quantum_darwinism_results.md)
  assigned a square-root factor. The [Q3 verification](../../../../FORMULA/baselines/v1/verification/phase_2/verdict_2_Q3.md)
  explains why recovering the assigned scaling cannot verify copying.
  Here a single role has to discriminate every source alternative.
* [Q54's review](../../../../FORMULA/baselines/v1/questions/critical_q54_1980/_archive/investigation_reports/ZUREK_QD_DEEP_DIVE.md)
  distinguishes individual fragments from a pure state's entire
  complement. Its [dataset catalog](../../../../FORMULA/baselines/v1/questions/critical_q54_1980/_archive/EXPERIMENTAL_DATASETS.md)
  describes a proposed test of a doubling claim. No experimental
  data or universal doubling law is assumed here.
* [Semiotic light cone, Axiom 4](../../../../FORMULA/baselines/v4/SEMIOTIC_LIGHT_CONE_1_1/02_THE_SEMIOTIC_AXIOMS_2_2.md)
  proposes counting separate records. [Compass independent routes](../../birth_of_a_compass/independent_routes/README.md)
  separates agreement from independent causal access. We therefore
  check disjoint decoding and predictive necessity separately.
* [The preceding clock study](ENDOGENOUS_RESULT.md) allowed the last
  receiver to change with another variable. Here the binary census
  covers every bijective labeling of the orbit, and we explicitly ask
  which features survive that freedom.

The physics motivation is the independent readability of records in
distinct fragments in [Ollivier, Poulin and Zurek](https://arxiv.org/abs/quant-ph/0408125).
This is a finite diagnostic inspired by Quantum Darwinism. It does
not derive a system/environment split, decoherence or physical access
by separate observers.

## 1 · What closes without picking coordinates?

Start with a global reversible step U with equally spaced eigenphases.
No initial ray, factorization, readout or graph is passed in. The
[full orbit criterion](ENDOGENOUS_RESULT.md) gives orthogonal cyclic
representatives by equalizing spectral weights. A different commuting
phase choice produces a second such orbit for the same U. The identity
control cannot supply these orbits.

Let two slots be equivalent if a distinction gives the same answer on
them. Its answer updates autonomously if equivalence survives a tick.
On a finite cycle, forward invariance gives backward invariance too.
The offsets equivalent to zero then form a subgroup of the cyclic
group. Conversely each subgroup gives an exact closed partition.

| Orbit length | Possible numbers of autonomous classes | Smallest nonconstant rule |
|---|---|---|
| 8 | 1, 2, 4, 8 | Tick modulo 2 |
| 27 | 1, 3, 9, 27 | Tick modulo 3 |

These classify partitions **on a chosen orbit**. Minimizing without
a resolution requirement leaves one periodic symbol, with no pair
of observers. Retaining every position takes all D classes. The
previous Lab distinction between a chosen prediction task and complete
resolution matters here.

There is also a physical ambiguity. In all six presentations the
commuting phase rotation mixed each slot with itself and an adjacent
slot. A diagonal cut containing one but excluding the other cannot
remain a fixed projector under this rotation. The largest squared
overlap between the two slot bases was about 0.8265. Even a unique
combinatorial partition need not pick out a physical readout.

## 2 · Which links are indispensable?

Now condition on three q-symbol roles that together label each of
q³ slots exactly once. This extra model class makes every combination
occur without choosing any physical intervention. Binary cases are
exhaustive after putting 000 at the origin. Ternary cases use the
6,561 frozen recodings of the low digit of a base-three counter.
Counts below refer to labelings, never to independent trials.

A directed link i → j means two visits differing only in i give
different next j values. Its strength is the fraction of such pairs
that disagree. On dropping i the best deterministic predictor on each
remaining context returns its most frequent next j. Its error count
is the context size minus that largest frequency. Positive total error
is equivalent to the link's presence. This tests necessity for the
specified prediction even after refitting.

**Recursive** means every role can reach every other by cross-links.
It is equivalent to no proper nonempty subset updating autonomously.
A subset is closed exactly when no links enter from outside, since
any two hidden tuples can be connected by single-coordinate changes.
A graph that fails strong connectivity has a source component of
this kind. All subsets were checked directly.

**Structurally necessary** additionally means that deleting any one
cross-link breaks strong connectivity. Self-dependence is recorded
but excluded from this test. This is a property of the inferred
dependency graph. We have not cut an actual quantum coupling.
Moreover, unrestricted recoding can still find the smaller autonomous
partitions of round 1. The roles are indispensable only under the
stated resolution and coding.

| Family and filter | Labelings | Directed shapes | Shortest distances | Earliest changes | Weighted shapes | Distinct role partitions |
|---|---:|---:|---:|---:|---:|---:|
| Binary recursive | 4,560 | 4 | 4 | 4 | 19 | 105 |
| Binary structurally necessary | 72 | 1 | 1 | 1 | 2 | 2 |
| Restricted ternary recursive | 6,552 | 1 | 1 | 1 | 214 | 2,196 |
| Restricted ternary necessary | 0 | 0 | 0 | 0 | 0 | 0 |

Each geometry column counts different matrices up to simultaneous
role permutation. Earliest change uses the actual first unequal outputs
from visits initially differing only at the source. Role partitions
also quotient symbol names and cyclic origin. The graph was inferred
from a full transition table. No spatial network was reconstructed.

The earlier A,B,C example and its C XOR A recoding both pass recursion.
The first A → B change takes two ticks in one and one tick in the other.
Neither passes the stricter removal test.

### Why only the line survives in the binary case

A minimally strongly connected directed graph on three vertices either
contains a directed triangle and nothing else, or every edge belongs
to a two-cycle. In the latter case minimality leaves a bidirectional
path. The triangle would give each binary output at most two inputs
including itself. Each output is balanced by reversibility. Every
balanced Boolean function of at most two bits is affine over the
binary field, as the six balanced two-input truth tables show.

An affine permutation on three bits cannot be a single eight-cycle.
Its augmented 4 by 4 binary matrix M would have order eight. Then
(M−I)^8 = 0, so the nilpotent matrix M−I already has fourth power
zero in dimension four. Consequently M^4 = I, a contradiction.
The remaining path is forced. This explains the shared shape without
invoking spatial dimension or entanglement.

Two surviving witnesses, with slots written in decimal for bits ABC,
show what remains free.

| Cyclic order | A → B | B → A | B → C | C → B |
|---|---:|---:|---:|---:|
| 0 1 2 4 7 3 5 6 | 2/4 | 4/4 | 4/4 | 2/4 |
| 0 1 2 6 4 3 7 5 | 4/4 | 4/4 | 4/4 | 2/4 |

Even the number of links of strength one differs. The same shortest
distances do not imply the same response frequencies.

## 3 · Can independently readable records select the geometry?

On the uniform full cycle, disjoint roles are statistically independent
at a common tick. A function of one that is always recoverable from
another must be constant, since all pairs occur. This holds at every
later tick by bijectivity, even for a proposed symbol of the past.
There is no unconditional shared nonconstant record in this model.

The conditional test fixes both companion values and varies the
source over all q symbols. For each of 3q² contexts all three outputs
must individually distinguish the q alternatives. The source can
change code. Recovery can use the time and context. These known
companions are a resource. We tested one tick and uninterrupted
readability at both ticks one and two.

| Binary criterion | Labelings | Shapes | Weighted shapes |
|---|---:|---:|---:|
| Recursive, a full copy at tick 1 | 4,032 | 4 | 19 |
| Recursive, full copies at ticks 1 and 2 | 1,008 | 2 | 9 |
| Recursive, maximum score of 4/12 contexts | 432 | 2 | 6 |
| Every link necessary, full copy at tick 1 | 72 | 1 | 2 |
| Every link necessary, maximum score of 2/12 | 72 | 1 | 2 |
| Every link necessary, full copies at both ticks | 0 | 0 | 0 |

For the first witness, ticks 1 and 5 read 001 and 011. Only B differs.
One tick later they read 010 and 101. Any single role distinguishes
the two. Another tick gives 100 and 110. Only B still distinguishes
them. This is a loss of local readability with information preserved.

**Why two ticks fail.** Only the middle of the path can affect all
three outputs in one tick. Each endpoint updates from the middle alone
or the XOR of the middle and itself, possibly complemented. Those are
the balanced functions that use the middle. At least one endpoint
must use XOR. Otherwise the endpoints always agree or always disagree,
contradicting bijectivity. After a full copy all three bits differ
between alternatives. In that XOR both inputs flip, canceling the
difference on the next tick. The proof covers every qualifying binary
coding and allows a different decoder at each tick.

**Ternary limitation.** No ternary coding tested gives a full copy.
In the chosen family the middle and high digits are ordinary counter
digits. At fixed current value each can advance by zero or one only.
At least one is a companion of any chosen source. Its two possible
outputs cannot identify three symbols. This failure was built into
the family's limited coverage. We make no all-qutrit claim.

**Coherence control.** For representative successful contexts an
equal coherent sum of the initial visits evolves to three separately
decodable symbols. Dephasing gives a separable mixture of product
outputs. Tracing out even one role removes every cross term because
that role distinguishes all branches. The one- and two-role states
therefore coincide between preparations. For binary records the
source's mutual information with each fragment is one bit in both.
With both fragments together it is two bits for the pure state and
one for the mixture. The two-bit value is not two independent
classical answers. The real and complex binary slot calculations
coincide. There was no successful ternary context for this control.
Identity produces no copies.

## Reproducibility and stop

Frozen in `133a6591f`. The independent checker enumerates the two
families again with integer tuple transitions, role partitions as bit
sets and explicit paths and link removals. Two orientations each
of real 8, complex 8 and complex 27 verify the same cyclic law.
The combinatorial census is shared across orientations and fields.
Checks use 1e−8 tolerance for floating-point identities. An initial
diagnostic requiring every pair of basis vectors to overlap above
a numerical cutoff was too strong for the 27-cycle. We checked
self and adjacent mixing, which suffice for the cut argument.
No eligibility rule or sample was changed.

The main ledger run took 0.87 seconds and 105,280 KiB peak resident
here, excluding the independent replay and viewer. It requires full
matrix access, the full cyclic order and all context pairs. The
binary census scales as (D−1)! and was not extended to 27!.
One cycle remains sufficient to predict the underlying motion.

Ledger SHA-256 `5a99ab30f03ed74515f4f05abaed39d8f64475c0ebc5396dd04587ad04f7981a`.

**Stop at 3/3.** No unique weighted geometry, persistent redundant
observer or spatial dimension established. No new supplied-network
branch or tuning round. OFF-FRAME for a complexity crossing.
