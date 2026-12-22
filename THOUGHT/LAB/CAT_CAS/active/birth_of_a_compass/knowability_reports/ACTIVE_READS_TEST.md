# Which observation puts an answer within reach?

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_active_reads.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, choose observations from unresolved program behavior
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/042

[Plan](../../../../_research/gates/compass-counterfactual/042.plan.json) · [Previous stop](relevance.md)

## Information boundary

No examples at start. Every policy gets the same simulation of all binary
programs using each of the five inputs once and D (clipped subtraction),
H (folded sum) and A (absolute difference) from the existing byte library.
No hints about shape, wiring or operator. Enumerate recursively by ascending
left subset bit mask (bit 0 is a), then D,H,A, then left and right tree
indices. Skip H,A if the left mask exceeds the right. Leaves are raw bytes.
Use the first representative for each distinct simulated menu vector.
This is a supplied finite prior. We are testing measurement discovery
inside it, not open grammar invention or computational scalability.

Only 128 candidate inputs, in order. Use the 32 lexicographic corners
(0,255), then default_rng(120240).integers(1,255,(96,5),dtype=int16).
This menu is public. Computing hypothetical answers to these rows is
charged separately from observing the target. Each arm gets a fresh
point oracle. It may only request one index per turn and pays one byte
response. No full target table is computed. No target-driven search
cache. Save all traces and predictions before any external grading.

## Frozen decisions

Initially all distinct menu behaviors survive. Filter by each actual
reading. Stop at one surviving behavior and emit its representative.
At eight readings without agreement abstain. Never reuse a paid index.
Choose only by the following policies. Ties go to lowest menu index.
Entropy means empirical bits under uniform surviving menu behaviors,
rounded to 10 decimals. Use counts only.

* Live. For every first question group the survivors by predicted answer.
  Count the members of groups that are singletons or can each be completely
  separated by some one further question specific to that group.
  Maximize this count, then entropy. Repeat from the new evidence.
  A nonseparable group can still have individual lucky identifications.
* Adaptive entropy alone. Also minimize sum of squared group sizes and
  minimize largest group, both with entropy as second key.
* Static. Greedily maximize joint entropy of the whole query prefix
  on the starting population without observations, for eight queries.
* Random. First eight indices of default_rng(120243).permutation(128)
  shared across all tasks.
* Donor. The next task modulo 81 of the same shape supplies its live
  indices only. Append unused static indices to reach eight if necessary.
  Filter with the recipient's own readings. Charge donor acquisition
  separately as a retrospective control.
* Diagnostic single intervention. Force only the second question from
  the donor when available and resume live from the recipient evidence.
  Report signed effects separately. Exclude this arm from price rivals, since it requires extra donor access and is
  not an independently deployable baseline. Report all signed deltas.
* Rename. Repeat live under the global byte permutation y -> 255-y
  applied to both answers and simulation. Check the decoded transcript
  including survivor counts and declaration exactly.

Uniform arm ceiling 8 paid rows per task. Charge each arm the 26,880
programs and 128 simulations each, report selector calls, terminal
ambiguity, runtime, peak RSS and grading separately. Identical simulated
states may share decision work. No runtime win is claimed.

## Targets and evidence

For family f in plan order and j from 0 to 80, permute the input columns
by default_rng(100*f+j).permutation(5) where f is the numeric suffix.
Low to high base-three digits of j select D,H,A, numbered 0,1,2,
for operations p,q,r,s respectively. On permuted inputs a,b,c,d,e use

    fork    s(r(p(a,b),q(c,d)),e)
    elbow   s(p(a,b),r(c,q(d,e)))

The shapes differ from 041. Enumerate all assignments. Equivalent
functions can recur. No claim of 162 statistically independent tasks.
After sealing, require zero errors on the earlier corners, five-level
grid, 8192 random inputs per case (byte_examples.tests with seed
100*f+j) and three pinned image streams. All arms use the same rows.
A mistaken declaration or abstention earns zero. Exact recovery at t
earns 9−t credits for meeting successive deadlines t through 8.

Capability requires at least 65 exact per shape, no false live outputs,
at least nine credits per shape over donor and static, and one case per
shape gaining over donor with the same first question, different first
answers and different second questions. Verify label invariance, replay
survivor sets and choices, reproduce blind scores and validate the plan
costs. Report live against the strongest comparator per shape separately.
Competitive advantage requires nine credits over that comparator in
each shape. One census only. Stop on any failed condition. No retuning.
