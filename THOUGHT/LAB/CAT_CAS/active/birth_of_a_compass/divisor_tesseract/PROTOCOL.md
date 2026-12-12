# Can the blind Compass recover an energy-labeled divisor cube?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B divisor.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish graph identity from energy orientation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite arithmetic test in a constructed graph

Construct the divisors of 210 by enumeration. Connect two divisors when
their ratio in increasing order is prime. An observer is given the
complete anonymous adjacency graph with neither integers nor moves
labeled. Reuse the two unmodified [blind geometry solvers](../blind_geometry/blind.py)
on 32 separately scrambled codebooks per method. The learners know
to test the binary-product hypothesis. Verify the inferred dimension,
all edges and complementary divisors with the hidden data after fitting.

Require that both solvers reject degree-preserving, bipartite edge swaps
between parallel edges. Also test the correct graph with the energies
of adjacent vertices exchanged. It should pass graph recognition and
fail energy consistency. Do not train on controls.

Use exact ratios in place of floating logarithms. If $E(d)=\log d$,
an unsigned change gives $\exp(|\Delta E|)$ as a positive rational.
Never hand over the absolute energy of a vertex. Enumerate embeddings
compatible with the unlabeled graph, then with the magnitudes of the
one-step changes. Derive the prime labels from those changes.

Predict 384 coordinate assignments for the graph, 16 after one-step
magnitudes, two after adding three unsigned two-step comparisons sharing
one axis, and one after a single signed edge. Verify the last two are
related by simultaneous complementation. Exhaustively check the number
of surviving assignments under all choices of one, two and three
two-axis comparisons at the same anchor and every choice of final
signed axis. Check that using one-step signs alone needs all four axes.
The 32 codebooks test independence from names. The finite enumeration
checks the counts. This construction has no gravitational interpretation
built into it.

carrier: catalytic_tape
geometry: prime-ratio edges and complementary divisors
tape-native loop: borrow graph or energy readings, restore, verify, infer
repro: python3 -B divisor.py --check
hardware dependency: none
