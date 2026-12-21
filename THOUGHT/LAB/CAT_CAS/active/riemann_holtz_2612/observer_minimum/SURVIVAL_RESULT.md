# Repair forces a separation between records. When does it force a triangle?

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B survival.py --verify && python3 -B survival_check.py && python3 -B survival_view.py
Research-Gate: diagnostic theory, three rounds complete, stopped

[Goal](GOAL.md) · [Frozen protocol](SURVIVAL.md) · [Interactive repair](survival.html) · [Ledger](survival.json) · [Calculation](survival.py) · [Cross-check](survival_check.py)

**The part that emerges without naming parts of the system is a partition of
its possible inputs by their futures.** For exact recovery, damage to different
records must leave distinguishable alternatives. The open model realizes
this as orthogonal subspaces leading to distinct next records. It does
not pick out which disturbances are local. Once we ask for protection
against an unknown change to one coordinate, three coordinates become
the minimum. In the smallest binary case every one must influence both
of the others. The same law at size 16 admits incompatible geometries.

Try the [replay](survival.html). Start with 000, write a 1 in A, and apply
the rule. The damaged 100 advances to 111. Now change C to 0. The 110
advances to 000. Every tick restores the ability to handle the next
mistake. The law never receives the position of the mistake.

## 1 · What the undivided dynamics specify

The closed control is a globally rotated reversible clock. The positive
control was deliberately built to cycle through q records and discard
information. Discovery received only its globally mixed Kraus operators.
We supplied no split, graph, observer, factor labels, fault addresses or
readout to that procedure. Access to the entire law is an analyst's
privilege. The experiment does not derive a repair law from a clock.

A generic probe output separates the recurring rays by distinct nonzero
eigenvalues in all 24 presentations. Follow one ray around its orbit to
name the rays h_b. Pulling back the projector on the next ray through
the channel gives E_b. The checks verify the full identity

    Φ(ρ) = Σ_b tr(E_b ρ) |h_(b+1)⟩⟨h_(b+1)|     (indices modulo q).

The E_b are mutually orthogonal projectors of rank m = D/q, sum to the
identity and contain their respective h_b. The cross terms vanish.
Rotating the rest of each subspace while fixing its healthy ray leaves
the law unchanged. There is no distinguished basis of damaged states.
A second reconstruction uses the image of the identity and a different
full-rank probe. Both probes are numerical tools used outside the system.

**A limit independent of coordinates.** Suppose a perturbed record and
a different healthy record must evolve to perfectly distinguishable
outputs. Pull an output test back through the channel. The resulting
positive operator bounded by the identity must have eigenvalue 1 on the
first input and 0 on the second. Their supports must be orthogonal.
Thus the spans of all allowed damaged states of different records must
be orthogonal. Conversely, given orthogonal spans an open channel can
project onto them and prepare the correct successors. This criterion
generalizes to any finite number of perfectly distinguishable records.

No exact law meets this requirement for *every* small global disturbance.
A rotation of h₀ toward h₁ by any nonzero small angle overlaps h₁.
At 0.1 radians the open model missed its pure target by trace distance
sin²(0.1) = 0.0099667111 in every case. Subsequent clean steps just
cycle the mixture. The closed clock preserves the initial overlap.

**What adding a fault model changes.** For each unordered multiplicative
shape of D, including D alone, try one coordinate for each factor. In
these cases each coordinate can represent all q symbols. A known lost
position leaves the answer readable exactly when every pair of codewords
differs in at least two positions. With an unknown replacement, distance
two fails. For example 01 can come from 00 or 11. Distance three is
necessary and sufficient for disjoint sets of words within one change.

For radices r_i the number of words per set is V = 1 + Σ_i (r_i − 1).
Choose constant words for the healthy symbols. When the sets are disjoint
and V ≤ m, put each set in its own recovered subspace, mapping its center
to h_b. Extend each orthonormal set to a basis. This constructs a possible
coordinate system for the same channel. Nothing in the channel selects
these coordinates. The lower bounds concern product words and this
precise replacement rule.

## 2 · Can repair continue after repair?

Every Kraus operator takes the entire span of each allowed error set
into the next healthy line. This includes superpositions of faults for
a fixed symbol. The complete output is clean again, so induction gives
every finite sequence of at most one such replacement per tick, even
when the same position keeps failing. We checked every ordered pair of
successive damaged words, counting an unchanged word once per symbol.

| D | Candidate coordinates | V | Pairs per presentation | Presentations |
|---|---|---:|---:|---:|
| 8 | 2 × 2 × 2 | 4 | 32 | 4 |
| 16 | 2 × 2 × 4 | 6 | 72 | 4 |
| 16 | 2 × 2 × 2 × 2 | 5 | 50 | 4 |
| 27 | 3 × 3 × 3 | 7 | 147 | 2 |
| 81 | 3 × 3 × 9 | 13 | 507 | 2 |
| 81 | 3 × 3 × 3 × 3 | 9 | 243 | 2 |

All 2,410 pairs passed across these descriptions. All other tested shapes
failed the unmarked replacement criterion, including every shape at
D = 2, 3, 4 and 9. A known loss of access needs only two positions.
We did not permanently destroy a part or damage the repair law itself.

**What pays for the reset?** For a fixed starting symbol, V orthogonal
alternatives must leave the same visible pure state. A reversible repair
must retain their distinction elsewhere. If that protected store persists
untouched by faults, each prior history combines with V orthogonal new
alternatives. Reversibility preserves all those distinctions. After t
ticks the store needs at least V^t orthogonal states.

| Minimum protected dimension | 1 tick | 2 ticks | 3 ticks | 4 ticks |
|---|---:|---:|---:|---:|
| Three binary positions | 4 | 16 | 64 | 256 |
| Three ternary positions | 7 | 49 | 343 | 2,401 |

This is a worst-case dimension bound for exact reset with fresh arbitrary
faults and no discharge of history. It rules out indefinite repair by a
finite closed store under those assumptions. The supplied open step uses
D linearly independent Kraus operators and releases information to the
environment. No energy or hardware cost is inferred.

**What survives?** The coherent equal sum of the q healthy rays gives
exactly the same output as their uniform separable mixture in the
candidate product frames. Its overlap probability with the ideal
coherent target is 1/q. The protected information is classical. This
experiment gives no evidence that entanglement is required.

## 3 · The semiotic triangle and a counterexample

At D = 8 the healthy words must differ everywhere. Rename digits to get
000 and 111. Their two sets of four damaged words fill the entire space.
There is exactly one decoder, majority. Each output is the complement
of that majority because the record must advance. Hold two inputs at
0 and 1. Changing the third changes every output. Each input matters in
two of its four possible contexts. Omitting any one makes correct repair
impossible, even on the permitted faults alone.

This yields the bidirectional triangle of functional dependence, with
self-dependence omitted from the drawing. All six permutations preserve
the rule. There is a genuine recursive feature here. What the system
regenerates becomes the basis for its next discrimination. In
[Peirce's account of signs](https://plato.stanford.edu/entries/peirce-semiotics/),
sign, object and interpretant have different functions. This rule gives
no invariant assignment of those functions to the three positions.
A possible interpretation across successive events remains open.

The [earlier board deduction](../../../../_refactor/handoffs/KBQA-20261221233348.md)
used a different premise. In a fixed three-vertex graph, deleting the
third vertex leaves only the two direct arrows to provide mutual reachability.
Repeating this for each deletion forces all six arrows. Here the arrows
come from testing the response to changed inputs. They establish no
physical wiring or spatial dimension.

| Normalized centers | Balanced decoders | Classes under equal-size axis permutations | Essential inputs across the full table |
|---|---:|---:|---|
| 2 × 2 × 2 | 1 | 1 | 3 in all |
| 2 × 2 × 4 | 6 | 4 | 3 in all |
| 2 × 2 × 2 × 2 | 20 | 3 | 3 in 4 tables, 4 in 16 |
| 3 × 3 × 3 | 90 | 18 | 3 in all |

The ternary case leaves six all-different words. Allocate two to each
basin in 6!/(2!)³ = 90 ways. Eighteen tables preserve one transposition,
72 preserve only identity. Symbol labels are held fixed in these counts.

**Decisive comparison.** Keep the very same 16-dimensional channel.
One description uses two binary positions and a four-valued one. Another
uses four binary positions. In the latter, choose three of the six tied
words of weight two for each basin. The 16 tables using every input have
sorted sensitivities (2,2,2,6)/8 in four cases and (2,2,4,4)/8 in twelve.
These are counts of changing outputs over input pairs differing at one
position. Every table was realized by a change of basis inside the recovered
description, with its projectors checked against the original channel.

The tied words lie outside the promised one-fault histories. Hence those
histories alone cannot establish the necessity of a fourth input. The
table census fixes constant centers, including 0000 and 1111, and does
not classify every possible code. Two compatible descriptions already
suffice to disprove uniqueness.

## Provenance and stop

The Lab graph led to the Compass [repair plan](../../birth_of_a_compass/anonymous_memory/REPAIR.md)
and [Shuttle comparison](../../birth_of_a_compass/knowability_reports/shuttle.md).
The first separates register recovery from new measurements. The second
shows how the apparent need for repair changes with a choice of evaluation
order. Here we held the channel fixed and varied the representation.

Protocol frozen at `be3d351f4`. Two rotations per size, seeds 73031 and
73032, with separate Kraus rotations. Real and complex binary cases and
complex ternary cases. Numerical tolerance 1e-8. The checker shares the
generator and separately verifies the channel, shape coverage, two-tick
counts and all 117 tables. Ledger SHA-256
`0268ce65b52eaaaa56c44414ea47f698e4e2d9432d5f841b7b56dbbf91b02f70`.

**Stopped at 3/3.** The missing physical premise is which disturbances
can occur independently. Survival constrains the distinctions that must
remain separate. Counting positions already assumes a way to localize
damage. No supplied observer, emergent spatial dimension, unique split
or derivation of the reset mechanism is claimed. OFF-FRAME for a complexity crossing.
