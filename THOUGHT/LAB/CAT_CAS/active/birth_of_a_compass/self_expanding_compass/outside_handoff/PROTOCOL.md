# Outside transfer on the published sender tasks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer active acquisition to independent handoff problems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: published finite private-context tasks without policy tuning

Use the [independently developed handoff benchmark](../../../../../_refactor/HANDOFF.md)
from commit `c28bc245`. Its [generator](../../../../../_refactor/handoff_study.py)
and reference solution predate the [frozen acquisition lineage](../learning_to_inquire/REPORT.md)
at `f7e1a83f`. All 15 task definitions, their order, canonical column
order, row multiplicities and resource ceilings come from that study.
No local tasks may be inserted or omitted.

The benchmark and published optima were visible to the experimenter
before training. The local curriculum used the idea of a later private
context. The learner received no outside demonstrations, response tables
or outcomes during training. This is an independently authored public
transfer test, with prior exposure to the task description. A completely
blind test would require fresh design. Never change the learned policy
or the adapter after seeing performance in this evaluation.

## Matched opportunity

Reopen the [same final core](../learning_to_inquire/reader3.holo)
and use the same accumulated tools and data. Compare its active
acquisition program to the initial all-pairs rule restored in that
packet. Also apply each intermediate rule. Permit a single call to
the frozen greedy tree builder for each public input table at its
published worst-case read budget. Use only the allowed questions, at
unit price. The sender sees no private context. A reader may stop
only if each possible context has a determinate answer. No further
steps after stopping and no backtracking. The old active diagnostic
score and the analytic conflict-per-price comparator coincide with
the initial and final rules respectively when their coefficients
match. Record any such identities.

Each leaf holds a partial map from receiver contexts to answers.
Supply the same exact graph coloring operation to every reader.
Join two leaves if some common context requires different answers.
Color the leaves within the published number of symbols. Exhaust
the feasible color assignments up to relabeling if necessary.
This operation can compress an existing tree. It cannot change its
observations. The message and context are the only inputs to the
decoder. Charge all candidate splits, coloring attempts, states,
retained symbols, queries, restoration checks and replay separately.
The adapter, coloring algorithm and optimality references are supplied.

## What counts

Freeze the adapter, truth checks, formal obligations and input hashes
before applying the new or old rule. Commit the results of the
discovery phase before using the sealed encoders in a new process.
Release only a complete tree with a message code that fits both caps.
Test every legal sender input and private receiver context. Replay all
four-port protocols with the original reversible phase implementation.
Use independent direct integer moments on the full sparse-clock domain
and check restoration of every transmitted symbol. A failure to finish
the tree, an incompatible message, excessive consumption or a wrong
answer earns zero. Record success without the symbol limit separately.

The primary endpoint is success under **both** published ceilings in
canonical order. Require at least two more complete tasks out of 15
than the initial acquisition rule and no regressions. The suite is
a finite census across two related groups of problems. Do not assign
a binomial confidence interval or interpret related rows as independent
trials. As a sensitivity analysis repeat the search in 32 matched
permutations of each problem's column order. Use Python Random with
seed 842000 + 100 times the zero-based task number + permutation
index from 0 to 31. Record feasibility before deployment only for
that diagnostic. Never use permutations to replace the primary result.

Compare to all published solutions with the benchmark's own check.
Inspect failures even if the primary criterion passes. A failure of
the greedy procedure at the allowed depth does not prove the task
impossible. The independent solution already witnesses feasibility.

carrier: catalytic_tape
geometry: cost-bounded partitions of sender inputs before a private decision
tape-native loop: borrow, acquire, encode, uncompute and verify restoration
repro: python -B run.py check
hardware dependency: none
