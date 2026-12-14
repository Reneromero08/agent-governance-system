# Which parts of the island hopper moved the boundary?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B ring_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate how retaining and advancing verified islands changes reachability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired historical chain tests with declared register accounting

On the original twenty-island chains the connected cases went from
**1/15 to 15/15**. Disabling new anchor insertion without removing
signature updates lost all fifteen. With only the most recent
signature per side, six were lost. Local evidence can get a search
out of a cluster, and a short memory of visited regions can matter
well beyond the first crossing.

[Paired replay](ring_check.py) used the Gen-4 solver at `fe49aa39d`
on the [same 70 cases](ISLAND_CHECK.md) and the same 2,500,000
operation cap per graph as Gen-3. Changes existed only in memory.
Every variant answered all 35 negatives correctly and finished within
budget. Operations are graph interface charges over all 70 instances.

| Intervention | Connected 6 / 20 | Connected 20 / 15 | Operations |
| --- | ---: | ---: | ---: |
| Gen-3 | 20 | 1 | 39,572,674 |
| Gen-4 | 20 | 15 | 19,922,740 |
| Skip hopping phase | 0 | 0 | 15,908,816 |
| Never enqueue a new anchor | 0 | 0 | 16,507,440 |
| Keep only the latest signature per side | 20 | 9 | 30,300,478 |
| Use maximum walk time after calibration | 20 | 11 | 17,128,546 |
| First pass alone | 20 | 13 | 17,033,230 |
| Both passes FIFO, original two seeds | 20 | 15 | 18,643,930 |
| Constant distilled score | 20 | 15 | 19,922,740 |
| Remove the 32-bit loan | 20 | 15 | 19,922,740 |
| Relabel vertices and repack graph | 20 | 14 | 19,789,754 |

On this panel a second attempt helped. The same result with FIFO
in both passes means a change of queue order was dispensable here.
The first pass missed seeds 12502 and 12503. After relabeling and
repacking, even the two-pass solver missed 12503 at n = 320.
Vertex labels and adjacency order can both change the sampled walks.

The constant score and missing loan preserved answers and operation
counts independently on every graph. The original toggles two bytes
and restores them without using them in a search decision. Removing
the loan reduced the declared peak by 32 bits. This meter records
declared registers. It cannot establish the actual cost of queues,
sets, hash checks or other live Python values. A [separate positive
control](BORROW.md) shows how to test whether a restored value steers
a search.

[Receipt](ring_check.holo) covers these chains only. The board's
other graph families, asymptotic performance and general directed
reachability are outside this test. For the Compass, test whether
retaining a few counterexamples from failed searches can direct
new questions while avoiding repeated work.

carrier: catalytic_tape
geometry: traversal of sparse bridges between well-connected regions
tape-native loop: toggle borrowed bytes, test search dependence by removing them, restore and check the digest
repro: python -B ring_check.py check
hardware dependency: none
