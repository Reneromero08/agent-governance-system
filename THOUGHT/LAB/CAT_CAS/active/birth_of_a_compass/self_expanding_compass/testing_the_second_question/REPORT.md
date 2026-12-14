# Does the confidence tetrahedron survive adaptive questions?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, locate the exact confidence boundary under adaptive acquisition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed permutations with uniform frames and complete conjugation replies

**Yes, for every finite adaptive policy in this four-port experiment
with a full public record.** Adaptation can reach new points inside.
Forgetting part of a reply can take the reported confidence distribution
outside. This is a property of a specific experiment and retention rule.

## The experiment

Keep the [original atlas](../../geometry_of_knowability/README.md)
with a uniform hidden signed permutation m on four ports. Ask if
the first two signs agree. Pick a signed permutation a and observe
the complete conjugate m⁻¹am. Retain the question, response, prior
history and any independent random choices. The confidence of a
cell of possible m is the fraction supporting its majority answer.

Let u, v and w be the probabilities of confidence at least 2/3, 3/4
and 1 respectively. The exact region allowing public mixtures remains

    0 ≤ w ≤ v ≤ u ≤ 1,    u − v ≤ 3w.

All four vertices already occur after a single question. We need
only check the last inequality and the absence of other confidence
levels. Its meaning is simple. Every three frames at exactly 2/3
confidence require at least one frame at certainty, counted across
the whole public experiment.

## From pairs to every finite sequence

[Neon's two-probe experiment](../../neon_compass_aids/knowability_bridge/complementary_and_2probe.py)
at 2c6c32ba motivated the check. Uniform sampling of orbit
representatives and uniform sampling of the original routes have
different weights. Both see the same six profiles.

| (u, v, w) | Single routes | Ordered pairs including repeats |
| --- | ---: | ---: |
| (0, 0, 0) | 224 | 24,128 |
| (1/4, 1/4, 1/4) | 32 | 384 |
| (1/2, 1/2, 1/2) | 20 | 4,344 |
| (1, 1/4, 1/4) | 64 | 1,024 |
| (1, 1, 0) | 32 | 384 |
| (1, 1, 1) | 12 | 117,192 |

All replies are unanimous on 117,192/147,456 = 79.476% of ordered
pairs. The representative-weighted rate was 73.681%. Both count
plans on which *every* possible reply resolves the question.

Two frames m and n return the same conjugate exactly when n m⁻¹
commutes with a. Thus the cell containing m after a fixed list of
questions is Hm, with H the intersection of their centralizers.
Intersect the initial group with every available centralizer and
repeat until closed. The resulting 175 partitions comprise the
initial one, 89 first reached by a single probe and 85 more reached
by two. No longer fixed sequence creates another partition. This
does not say the first two questions of every sequence suffice.

In an adaptive tree, every frame in a transcript cell follows the
same path. The next probe subdivides that cell using one of the
same intersections. Different branches may choose different probes.
Closure of the fixed partitions alone would leave the adaptive case open.

## A local inequality settles the adaptive case

Give each cell C an integer charge q(C). Count +1 per frame when
confidence is exactly 2/3, −3 per frame when it is 1 and 0 otherwise.
The [checker](run.py) verifies that the sum over the immediate
children never exceeds the parent's charge. It covers 7,027 cells
times 384 possible next probes. Identical subdivisions share a test.
There were 23,981 distinct strict subdivisions and 14,182 equalities.
The other steps either lower the charge or leave the cell unchanged.

The root has zero charge. By induction the sum over any finite
stopping tree is at most zero. It equals 384(u − v − 3w).
Conditioning on public randomness and averaging preserves the bound.
[FormalGen and Lean](Adaptive.lean) check the induction from the local
inequality and the implication for the facet. Python checks the finite
premises and all four confidence levels. It compares cosets against
the [literal response code](../../discovery_law/independent.py)
on 25,804,800 frame and partition updates. The Lean statements alone
do not certify that enumeration.

## One new point and one way out

Ask (3, 4, 2, −1). If the reply equals that route, ask (2, 1, 3, 4).
Otherwise stop. The extra question resolves 8 of 384 frames, giving
(1/48, 1/48, 1/48), absent from all six fixed profiles.

Now ask only (2, 1, 3, 4). Its cells are unanimous. Intentionally
store just four bins, each pooling three equal-sized reply cells
with a two-to-one vote. Every bin now has confidence 2/3, giving
(1, 0, 0). That violates the bound by one. This control changes
the stored evidence and reduces accuracy from certainty to 2/3.
It is a counterexample to extending the tetrahedron to arbitrary
summaries. An observer can use the inequality as a consistency
check if the prior, query and measurement rule are also known.

## Replay

Use the Lab Python and Lean environment with `python -B run.py check`.
The [packet](adaptive.holo) contains the 175 partitions, the charge
audit digest, integer counts, two example policies and proof receipt.
A fresh process reproduced it byte for byte. No training or change
to the other lane was required. This is a finite, post hoc check.

carrier: catalytic_tape
geometry: intersections of reply partitions, one confidence histogram per public experiment
tape-native loop: write the partition and transition record through a borrowed region, extract, undo and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
