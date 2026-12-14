# Which part of island hopping carried the result?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B island_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter

**Advancing to newly discovered islands mattered on the six-block
chains. The 32-bit tape restoration was independent of that advance.**

I replayed the [committed Gen-3 solver](../../../c_wall_1_stconn/moonshot_core/candidates/cand_stconn_eigen_buddy_gen3_distilled.py)
at 2ff013a45 on the exact six- and twenty-expander graph schedules in
[the original experiment](../../neon_compass_aids/blind_bridge_suite_v5/eigen_buddy_wall1_gen3_expander_hop.py).
These checks run in the Compass lane. The candidate, generators and
harness stayed untouched. Each control is built in memory from the
pinned candidate, with the original 2,500,000 graph-operation cap.

| Intervention | Six-block positives / 20 | Twenty-block positives / 15 | Correct negatives / 35 |
| --- | ---: | ---: | ---: |
| Original | 20 | 1 | 35 |
| Omit 32-bit register and round trip | 20 | 1 | 35 |
| Flatten the distilled score | 20 | 1 | 35 |
| Keep the local collision tests, forbid queuing another island | 1 | 0 | 35 |
| Omit the whole hopping phase | 0 | 0 | 35 |
| Permute vertex labels and repack | 20 | 1 | 35 |

No budget exceptions. In all 70 paired cases removing the tape
left the answer and number of graph operations identical. So did
replacing the scorer with a constant on these regular graphs.
The aggregate was 39,572,674 graph operations per such arm. The
permutation preserved aggregate recall but changed which twenty-block
positive succeeded. [Exact records](island_check.holo).

The solver walks forward from the source and backward from the
destination. Local random walks sample a region. A candidate exit
is tested by whether further walks return to familiar vertices.
A confirmed escape gives the queue a new anchor. A meeting of the
two searches can witness a directed path. Failing to meet does not
prove there is no path.

In this revision lines 191–197 allocate a local, reproducibly
initialized register and toggle two bytes. Lines 447–451 undo the
toggles, check the hash and free the declared catalytic allocation.
Lines 199–446 do not read that register. Island signatures and
frontiers live in ordinary Python collections. Removing the register
lowered the self-reported peak by 32 bits. The harness balances
declared allocations, which is different from measuring the actual
live Python objects. This comparison makes no space-complexity claim.

**Implication for the Compass.** A useful proposal can jump from one
region to another using a few representatives. A stronger catalytic
test must show where the borrowed state enters the transition and
what changes when it is unavailable. The reference graph results
are bounded observations. They establish neither a general directed
reachability solution nor a need for borrowed memory.

carrier: catalytic_tape
geometry: directed reachability across a chain of densely connected graph regions
tape-native loop: isolate the candidate's 32-bit round trip from the search, then restore the evidence carrier
repro: python -B island_check.py check
hardware dependency: none
