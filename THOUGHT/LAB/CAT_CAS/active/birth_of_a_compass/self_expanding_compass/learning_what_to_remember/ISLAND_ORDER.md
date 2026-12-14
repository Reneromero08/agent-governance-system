# One connected graph, four presentations

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B island_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate representation dependence in island search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired historical chain tests with declared register accounting

The Gen-4 hop missed seed **12503** at n=320 after a permutation
and repacking. Those operations change two inputs at once. The
[paired control](island_order.py) separates the name of a vertex
from the order in which the graph exposes its neighbors.

For a fixed bijection p, the label intervention replaces each vertex
by p(v) while preserving the positions of all outgoing and incoming
edges. The order intervention sorts each neighbor list by p(v) while
keeping vertex names fixed. Together they reproduce the harness
packing of the relabeled graph exactly. The single changes use the
same graph interface with alternative ordering. The edge sets are
checked, and an independent breadth-first search checks every label.

| Presentation | Connected seed 12503 | Original 15 connected with first permutation | Seven further permutations per connected graph | Disconnected with first permutation |
| --- | --- | ---: | ---: | ---: |
| Original reference | Found | 15/15 | 105/105 | 15/15 |
| Names alone | Found | 15/15 | 100/105 | 15/15 |
| Order alone | Found | 15/15 | 102/105 | 15/15 |
| Both | Missed | 14/15 | 105/105 | 15/15 |

For the original miss **only their combination** changed the result.
In the seven further reorderings each individual factor caused
misses on its own. Five name-only misses occurred at n=320. Order
alone caused one at n=320 and two at n=640. No timeout occurred.
The both-changed column's perfect second panel gives no general
protection. All 105 presentations in that column are transformations
of just 15 connected graphs. The unaltered reference reuses one
score per graph. The seven new orders were tested on positives only.

[Replay data](island_order.holo) uses the pinned solver and 2.5M cap
from [the ring comparison](RING_CHECK.md). The vertices can be
renamed without changing reachability. They seed and order parts
of the search. An informative robustness check is to hold a graph
fixed and vary either presentation variable before claiming that
the policy learned a property of the graph.

carrier: catalytic_tape
geometry: permutations of labels and oracle positions on fixed twenty-island chains
tape-native loop: original solver borrows and restores 32 declared bits, separate omission check in ring_check.py
repro: python -B island_order.py check
hardware dependency: none
