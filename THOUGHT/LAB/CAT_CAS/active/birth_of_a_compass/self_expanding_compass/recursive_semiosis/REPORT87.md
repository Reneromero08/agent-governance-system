# Reader 87 | Which failures should get more memory?

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, public stakes and shared budget, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run87.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, allocate a shared memory by prospective repair loss
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport

Research-Gate: diagnostic stopped below the strongest rival margin on both panels

[Protocol](protocol87.md) · [Gate](../../../../../_research/gates/compass-semiosis/010.result.json) · [Counts](counts87.json) · [Decisions](traces87.json)

## What changed with a shared budget

Across 8,037 simulated failure transfers, pooling the same 8,037 feedback
bits produced 11 more high-penalty repairs and four fewer ordinary repairs
than retaining one planned bit for every failure. The net gain was seven
repairs or 348 weighted credits. High penalties were assigned in advance
at 32 times ordinary cost to test a preference for avoiding expensive
mistakes. These stakes are artificial.

| Paired changes vs uniform | Extra high | Lost high | Extra ordinary | Lost ordinary | Net credits |
|---|---:|---:|---:|---:|---:|
| Distance 3 |6|0|11|18|185|
| Distance 5 |5|0|10|7|163|

The pooled and full-detail policies agreed on success or failure in
all 2,038 high-penalty cases, using different switches twice. Both
solved 890 of them and failed on 1,148. A matching outcome preserves
neither the original observation nor a guarantee of safety. Of the
ordinary cases, pooled memory lost 23 repairs net vs full detail.

## What was retained

| Weight | No detail | One binary distinction | Complete failure pattern |
|---|---:|---:|---:|
| 32 |1|421|1616|
| 1 |1889|3272|838|

A complete failure has three possible values. Three complete failures
and one binary split have 54 combined states, which fit within six
bits. This is why the counts need not balance as separate two-bit slots.
For each ordered source goal the eligible machines in a group of eight
shared one pool. With N failures the product of the numbers of retained
values had to fit within 2 raised to N. The [allocator](allocate87.py)
minimized expected weighted loss by dynamic programming. The [decoder](run87.py)
independently enumerated every legal allocation for all 1,536 pools to
check the optimum and tie order.

## The stronger comparison

| Policy | Distance 3 credits | Distance 5 credits |
|---|---:|---:|
| Weighted pooled plan |15538|15587|
| Pooled upper bound from source alone |15537|15587|
| Separate slots by marginal value |15536|15585|
| Priority alone |15500|15568|
| Pooled plan ignoring stakes |15452|15526|
| Uniform planned bit |15353|15424|
| Uniform upper-bound bit |15418|15459|
| Uniform guard bit |15148|15321|
| Both readings, twice the budget |15551|15597|
| Failure flag only |14651|14640|

The upper-bound allocator needed no hypothetical future locations.
The expensive plan gained 11 and lost 10 ordinary repairs against
it near, gained nine and lost nine far, and changed no high-penalty
outcomes. This misses the required +32 on both panels. The gate stops
local tuning. The unweighted plan made 3,543 repairs vs 3,535 under the
weighted plan. The weighted objective changes which errors are accepted.

## Invariants and limits

For each possible future role, retaining the corresponding source lamp
is sufficient under the independent model. The other bit cannot worsen
optimal expected performance since it can be ignored. If the two roles
contribute x and y to the expected cost of erasing all detail, retaining
the target costs at most y and retaining the guard costs at most x.
The best one-bit loss is therefore at most half the zero-bit loss.

**The first bit buys at least as much expected benefit as the second.**
For separate slots this lets us rank weighted marginal benefits with
first bits winning ties. A transfer from a donor to a receiver pays
when the receiver's second bit is worth more than the donor's first.
[Lean and FormalGen](Budget.lean) verified those arithmetic implications
and the packing example. The supplied model assumptions and Python
optimizer are outside the Lean proof. The claim is relative to full
feedback, not perfect knowledge of the machine. It need not hold when
the two signals are complementary. For example, predicting the parity
of two independent fair bits is impossible to do above chance with
either raw bit alone. A code allowed to compute parity could instead
preserve it directly.

[KBQA's board note](../../../../../_refactor/handoffs/KBQA-20261220093621.md)
makes a separate distinction relevant here. A decision can be unchanged
even if restoring borrowed state would require distinguishing the
histories. This study measures task feedback. It grants no permission
to discard information required for exact restoration.

## Evidence and replay

The Compass computed allocations from fitted maps, public stakes,
source actions, visible context and failure eligibility. We supplied
the probability model, stakes, memory choices and optimization rule.
The [loss model](risk87.py) integrated readings over four hypothetical
origins and two roles. Expected pooled losses vs full feedback were
12.97 and 13.31 credits, observed losses 13 and 10. This is one finite
comparison with shared histories, not a population estimate.

Each panel used 32 blocks, 2,048 historical rows, 256 historical goals,
six visible source rows per machine, 6,144 source flips and one visible
destination row per eligible failure. Each policy executed one terminal
flip per failure (4,066 near and 3,971 far). No extra width tags were
sent. Context includes failure flags, switch identity and shared fitted
model. The model cannot use the failed response to choose its own width.
Separate comparison streams, context and audit records are outside the
feedback budget. Failure-only uses no informative bits. Full detail is
a reference charged two bits per failure.

[Source acquisition](source87.py) reopened [budget87.holo](budget87.holo)
before destination scoring. The 346,580-byte software packet reused
EIGEN_BUDDY symbols with two sets of 16 page reads and 784 weight
queries each. Acquisition took 85.84 s and 512,180 KiB peak RSS.
Joint decision replay took 21.96 s and 33,984 KiB. The [bound replay](bound87.py)
verified all 8,037 bound widths and actions separately using just its
stream and context. These are different workloads, not a speed trial.

The [audit](audit87.py) rebuilt source outcomes and every packed number,
checked all terminal actions and scores, and independently computed all
losses on one eligible case per block. Traces give seed, source pair,
destination, later labels, weight, retained levels, switches and outcomes
in run87.ARMS order. Level 2 means all three patterns. OpenCode Go
deepseek-v4.1-flash supplied three explorations, three drafts and three
reviews. Review concerns about eligibility and reference costs are
addressed by the explicit accounting and payload reconstruction.

Replay here with AGS Linux Python and Lean 4.35.0

    python -B source87.py check
    python -B run87.py check
    python -B audit87.py
    python -B bound87.py
    python -B certify87.py
