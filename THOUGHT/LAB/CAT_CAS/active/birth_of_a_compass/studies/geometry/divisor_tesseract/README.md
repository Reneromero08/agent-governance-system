# What can an observer recover without knowing which way is up?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B divisor.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify what different energy measurements distinguish
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic finite graph with exact ratios and complete adjacency

**The two existing blind Compass solvers found all four axes in all 64
scrambled presentations.** To label the corners, an observer needs to
learn both which prime each axis represents and which way it points.

## A pair the unsigned observer cannot separate

Start at 6 or at 35. They are complementary divisors of 210. Toggling
the same prime in both states keeps them complementary. Let $E(d)=\log d$.
The table records $\exp(|\Delta E|)$ so all arithmetic is exact.

| Toggle from the starting corner | From 6 | From 35 | Unsigned ratio for both |
|---|---:|---:|---:|
| 2 | 3 | 70 | 2 |
| 2 and 3 | 1 | 210 | 6 |
| 2 and 5 | 15 | 14 | 5/2 |
| 2 and 7 | 21 | 10 | 7/2 |

Ask whether toggling 2 *raised* the energy. That single bit separates
the columns. More unsigned differences alone could never do it, because

$$ E(210/d)=\log(210)-E(d). $$

Complementation reverses the sign of every difference and preserves its
magnitude. This holds even when the observer chooses the next measurement
based on earlier answers.

## Exactly which symmetry survives?

The [experiment](divisor.py) enumerates the divisors of $2\cdot3\cdot5\cdot7$,
connecting two when the ratio of larger to smaller is prime. In binary
occupation coordinates each edge toggles exactly one bit. This construction
is the finite square-free sector of the [fermionic prime gas](https://arxiv.org/pdf/1306.5415#page=25).
The observer receives the complete graph of anonymous vertices. It never
sees absolute energies, integer labels or move names.

| Information supplied | Compatible assignments | Remaining freedom |
|---|---:|---|
| Anonymous graph | 384 | Choose any origin and order its four neighbors |
| Unsigned energy changes on all 32 edges | 16 | Orient each of the four prime axes |
| Three unsigned two-step comparisons connecting the four axes | 2 | Reverse every axis together |
| One signed edge in addition | 1 | All 16 divisors have names |

A cube automorphism is fixed by the image of one vertex and its neighbors.
Distances to those five points recover every bit. Every origin and ordering
can be realized by flips and permutations, so this gives exactly
$16\cdot4!=384$. Distinct unsigned gaps label each edge class. Each
two-axis comparison now says whether its two moves point the same way
(product of the two primes) or opposite ways (larger prime divided by
smaller). If these comparisons form a graph with $c$ connected components
on the axes, there are $2^c$ choices of signs. Each component has one
free initial sign. All other signs in it follow by propagation.

All six single comparisons left eight choices and all fifteen pairs left
four. Of the twenty possible triples, the sixteen spanning trees left two
choices. The four triangles left four because one axis was untouched.
The observer used a star of three comparisons and one sign before the
remaining probes were queried for the exhaustive audit. Without two-step
comparisons, a sign is needed on every axis. Supplying absolute energies
would make this a different problem, since every divisor has a distinct
energy and the energy-preserving group is trivial.

## Controls and scope

The [protocol](PROTOCOL.md) was frozen at 54b298a7. The original
[blind solvers](../blind_geometry/blind.py) use distance cuts and opposite
edges of squares respectively. Both were given the hypothesis that the
graph might be a binary product. Across 32 name permutations per solver,
they recovered all 16 vertices, 32 edges and eight complementary pairs.
They rejected 64/64 connected, bipartite, degree-preserving rewires.
On the correct graph, exchanging neighboring vertex energies broke
the consistency of the edge labels in 64/64 tests. The repetitions check
invariance to names. They are presentations of one graph. [Counts and
receipts](results.json)

Binary occupation creates the cube. The [Maass experiment](../../../automorphic_instruments/spectral_140_150/README.md)
uses a different state space and supplied modular symmetry. Neither
experiment identifies a gravitational singularity with a hypercube.

carrier: catalytic_tape
geometry: unsigned log-energy differences and a global reversal
tape-native loop: borrow edges and exact ratios, restore, check, infer
repro: python3 -B divisor.py --check
hardware dependency: none
