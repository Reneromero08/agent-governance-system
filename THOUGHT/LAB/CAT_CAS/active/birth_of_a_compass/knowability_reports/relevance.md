# When identical counts hide different consequences

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic witnessed capability and stopped competitive test for compass-counterfactual/041

**Capability passed. Competitive advantage failed. STOP_LOCAL_TUNING.**
The learner solved all 32 tasks. On 25 it recovered a distinction used
in a successful program where removing the contextual information lost
the solution and every previous standalone ranking failed. Directly
retaining the entire response profile produced identical search records
on all 32. The required lead was one task per family.

[Protocol](RELEVANCE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/041.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/041.result.json)
· [Sealed programs](relevance_programs.json) · [Ledger](relevance_ledger.json)
· [Paired results](relevance_pairs.json) · [Previous study](repair_team.md)

## A distinction the old measurement erased

In difference case 4, freeze the last two inputs at (0, 0) or (85, 0).
Across all 64 settings of the first three inputs, **both** choices
produce these counts.

| Output | 0 | 85 | 170 | 255 |
|---|---:|---:|---:|---:|
| Count under either choice | 36 | 14 | 10 | 4 |

The [measurement learner](relevance_codes.py) chose (0, 85, 85) for
the first three inputs. Now the first choice returns 0 and the second
85. That same context separates 30 pairs still tied by their histograms.
In the ledger see difference_110242, task 4, packet program 9, context 5.
The [search](relevance_search.py) kept a computation of clipped
subtraction on the last two inputs. Its outputs on the pair are 0 and
85. One level up, a separate learned test on the last three inputs
also matches a proper intermediate (packet program 19). Both survive
in the final program. Neither pooled ranking nor the fixed first context
solved this task.

## What generalizes

For a setting u of some inputs and context c of the others, write the
response as F(u,c). Pooling permits a different permutation of contexts
in every row without changing anything it records. Even a perfect
histogram cannot recover that lost correspondence. On a balanced grid
this permutation also preserves the joint counts of the answer and any
candidate depending only on u. This observation alone cannot explain
all failures of correlation on the additional random rows.

The relevant equivalence for substitution is

    u ~ v    iff    F(u,c) = F(v,c) for every available c.

A single shared context with different outputs refutes equivalence.
Renaming the states leaves the partition intact. A candidate program
matching that partition carries the distinctions forward, even if its
numeric values look unlike the final answer. Matching alone cannot
guarantee the rest of the program is expressible.

**Why the tie makes sense.** Suppose there are K distinct full rows
and H distinct histograms. Every successful refinement increases the
number of classes by at least one and never separates equal full rows.
Until all K are identified there is a separating context. Thus K−H
extra observations suffice with the specified search, at most three
when K is at most four. The bound is conditional. Five rows of a
five-by-five identity matrix have equal histograms. Three columns
leave two rows indistinguishable. This argument assumes access to
the table when selecting columns.

In the sealed packets, 112 of 800 input subsets produced usable codes.
Of these, 43 already had four histogram classes, 48 had two and 21
had three. **Each of the 69 incomplete usable partitions took just
one chosen context to reach four classes.** Every retained partition
matched the full table. A context is one column for every setting of
the subset, potentially many scalar observations. The learner inspected
all columns to select it.

## One registered census

| Exact programs | Exposure /16 | Difference /16 | Total /32 |
|---|---:|---:|---:|
| Initial absolute correlation | 0 | 0 | 0 |
| Wider restart | 0 | 0 | 0 |
| Corner interpolation | 0 | 0 | 0 |
| Retrospective union of 42 old rankings | 1 | 1 | 2 |
| Histogram alone | 3 | 4 | 7 |
| Scramble new labels within histogram classes | 3 | 4 | 7 |
| Histogram plus first context | 11 | 12 | 23 |
| Learned contexts | 16 | 16 | 32 |
| Full ordered responses | 16 | 16 | 32 |

Thirty answers were outside the old union. The stricter intervention
identifies exposure 3–8 and 10–15, and difference 4–15. All 25 have
a recorded failed substitution, a matching proper intermediate and
a lost solve on re-pooling. Ten exposure and eleven difference cases
have witnesses at multiple tree paths. This intervention removes
all contextual refinements together. It does not identify an individually
necessary node. Calibration reversal preserved answers and observations.

The experimenter supplied the stall trigger, exhaustive subset search,
greedy refinement, matching priority, search grammar, family-specific
previously learned operator and complete factorial sample. OpenCode Go
DeepSeek Flash helped review the design. Given anonymous traces, the
Compass found each collision, selected and recorded context programs,
then synthesized the byte expressions. The apparatus explicitly tests
pooling after a scalar search stalls. The learner did not infer that
diagnosis unaided, change its weights or invent the refinement algorithm.
Each task learns its own observations. No cross-task reuse claim.

## Work and verification

| Work for live search including the first pass | Exposure | Difference |
|---|---:|---:|
| Calibration rows | 18,432 | 18,432 |
| Vector subtractions | 1,331,204 | 1,141,032 |
| Priority evaluations | 196,956 | 182,448 |
| Pair-context comparisons including unsuccessful scans | 2,355,772 | 2,367,488 |
| Maximum packet bytes | 3,309 | 3,299 |
| Maximum expanded subtractions in a program | 90 | 75 |

Width 32. The full-profile control used the same counted search
operations. Each method had the same 1,024 grid and 128 random rows
per task. Each grid supplied 25 tables of 1,024 entries. The packet
sizes cover software .holo records embedded in JSON and exclude working
arrays. No speed, storage or sample efficiency win is established.
The old union cost 54,289,716 vector subtractions across both families.

Plan frozen in `470ba149f`, implementation in `5b9db128f`. An off-panel
smoke check corrected a missing final scan in the verifier before that
freeze. [Recording](audit_relevance.py) took 168.12 CPU seconds through
sealing all programs, then 8.00 through grading and recording. Total
elapsed 176.56 seconds, peak 420,704 KiB. Each program was checked on
32 corners, 3,125 grid points, 8,192 seeded byte rows and three archived
image streams of 654,300, 715,500 and 774,144 rows. These include
shared controls. Exactness on these panels is finite evidence. The
families share a designed shape and some target functions.

[Independent verification](verify_relevance.py) reconstructed the splits,
intermediate matches and evaluation results in 11.48 CPU seconds.
A full search replay took 170.88 seconds elapsed and reproduced the
sealed programs, ledger and paired results byte for byte.
From this directory replay with

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_relevance.py
../../../../../../.venv-linux/bin/python -B -W error audit_relevance.py check
```

The unresolved question is whether the learner can find a useful
distinction **before it has the full table**. On an incomplete table
a missing witness is uncertainty. Treating it as equivalence would
reintroduce the original error. No follow-up tuning or promotion.
