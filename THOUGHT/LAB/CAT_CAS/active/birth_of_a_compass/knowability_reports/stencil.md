# When an earlier measurement makes a cheaper experiment possible

FRAME: readout
OFF-FRAME: one-bit measurement design for unknown equality partitions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_stencil.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, reuse discoveries to measure before the task is known
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software measurement on archived fragments

Research-Gate: diagnostic feedback bounds and negative competitive result for compass-counterfactual/063

[Protocol](STENCIL_TEST.md) · [Registration](../../../../_research/gates/compass-counterfactual/063.plan.json) · [Decision](../../../../_research/gates/compass-counterfactual/063.result.json) · [Ledger](stencil_ledger.json) · [Previous static bypass](mortise.md)

**STOP_LOCAL_TUNING.** The Compass recovered every requested distinction and used fewer reply bits than any two-input method at the same batch boundaries on 31 of 32 banks. A simple three-input method beat it on those same 31 and tied on the other. The new result is a lower bound on how often a universally correct observer has to use feedback at these prices. We have no corresponding lower bound on how often it must invent a strategy.

## What changes when the observer learns something?

Suppose three earlier records are still anonymous. Testing a fourth against those three requires three one-bit readings if no distinctions are known. Now suppose an earlier experiment established that A and B differ. The third record P remains unresolved. The learner generated two questions.

1. Does the current record match A or P?
2. Does it match B or P?

Two positives mean a match to P, even when P repeats A or B. One positive identifies the indicated old class. Two negatives mean a new class. If A and B could coincide, two positives could equally well mean their shared class while P differs. The prior distinction certifies a reduction from three replies to two that **no** two-reply design could guarantee before. The proof below permits arbitrarily large pools.

All physical actions were already legal. The discovery enlarges the set of experiments that can safely replace a more expensive experiment. An observer that loses its class table can reconstruct the very same experiment from the earlier replies. The essential resource is access to those distinctions at design time.

## Contract and authorship

A bank has 256 opaque records. One mask compares the current record with up to three earlier positions and returns their Boolean OR. All masks for a batch are set before any of its answers arrive. No rewinds, raw values, task list or alphabet bound. After closing the stream the receiver must answer any pair equality request, on **every** possible partition. The budget measures one-bit replies. Every arm used 16 batches of 16. Costs below include the mask descriptions separately.

We supplied the channel, class decoder, collision criterion, search and method of assembling small designs. [The learner](stencil.py) started with individual comparisons, combined them by OR, chose a remaining collision and searched for rows that separate its two alternatives. It synthesized the masks without path or cycle templates. The same rule library served all banks. This is bounded program synthesis. Neither the search nor the choice of what to measure next was independently invented.

Let k denote the distinct classes already known at the last feedback boundary and d the previous unresolved records in this batch. Keep the earliest representative per old class. Multiple references to the same old class can be collapsed by OR in each row. A possible match set contains any subset of the d positions and at most one of the k representatives.

**Separation criterion.** Exactly the disjoint distinct match sets have to give different replies. They can coexist in one prefix by grouping their unresolved positions accordingly, giving any remaining positions fresh names. Empty denotes novelty. Intersecting sets cannot be different classes in that prefix. Once the preceding partition has been decoded, matching its class signatures and the empty signature suffices. Conversely, a collision permits two different choices for the current item after an identical prefix. Make all later items fresh and every later equality reply is negative. This argument holds with an arbitrary prefix transcript and also explains why costs add across positions.

For one through six references, each split into old and unresolved, at fan-in one, two and three, the [sealed library](stencil_rules.holo) has 81 designs. Search visited 55,429 stored states. An independent enumeration of permitted partitions checked decoding and ruled out 1,806,952 candidate sets one reply shorter. Any shorter separating set could be padded. The transfer compiler minimizes bits then wires over disjoint tiles from that library.

For five old and one unresolved, the learner returned masks 41, 50 and 7. In zero-based order these ask about {0,3,5}, {1,4,5} and {0,1,2}. This costs three bits against six singleton tests and a minimum of four bits at fan-in two.

## Why feedback is necessary even for a different compiler

Fix a batch boundary and grant the entire preceding partition for free. At a target within the batch let M have one row per mask and a column for each of the d unresolved predecessors. Its entries mark which wires were used. Include one additional column if k is positive, covering every reference to **one** chosen old class.

If there are fewer rows than columns, take a nonzero rational null vector. Each row hits both its positive and negative supports or neither, because the signed sum in that row is zero. These disjoint supports are legal rival classes. A zero column gives a rival against novelty. The replies are identical. This proves a minimum of d + 1[k > 0] rows. The calculation uses arithmetic to find the witness even though the replies themselves are Boolean.

For example, the first JSON bank uses six bits at index 16. Freeze the entire realized schedule from the start. Columns 0 and 3 sum to columns 1 and 2. Group {0,3} and {1,2} into different classes and let position 16 match either one. All fixed readings agree. Retain the first 16 observations instead and freeze the remaining schedule. At index 32 the column for position 16 is absent. A match there and a fresh item become indistinguishable. These are counterfactual prefixes after the cut, not a decoding error on the archive.

For n records and r batches of lengths b, summing the unresolved part alone gives

    B >= sum b(b-1)/2 >= (n^2/r - n)/2
    r >= ceil(n^2 / (2B+n)).

A single fixed batch needs all 32,640 bits at n = 256, achieved by singletons. This is a per-trajectory argument even if batch sizes depend on the transcript. Correctness must cover every continuation from the instant the masks are set.

There are also k+d distinct nonzero singleton columns, since a continuation can keep every pending position distinct. Hence m rows require 2^m >= 1+k+d. At most m columns have weight one. With three inputs per row, 3m >= 2(k+d)-m, so m >= ceil((k+d)/2).

For every possible interval, use the actual prefix class count at its start and sum the maximum of the applicable bounds at each target. Minimize this sum over every segmentation with r batches. Granting fully decoded prefixes and unrestricted redesign only helps the challenger. The first r whose lower bound fits the measured budget is a **necessary minimum**, with no claim of attainability. [Forward proof](stencil_bound.py) and [independent suffix check](stencil_check.py) agree on every entry.

| Family | Minimum required batches with arbitrary pools, by bank count | With at most three inputs | Adjacent merges excluded at unchanged local price, arbitrary / three | Explicit frozen suffix collisions |
|---|---|---|---|---|
| Markdown | 7 × 10, 8 × 6 | 11 × 6, 12 × 10 | 50 / 240 | 235 |
| JSON | 7 × 5, 8 × 8, 10 × 2, 16 × 1 | 11 × 3, 12 × 12, 16 × 1 | 88 / 240 | 237 |

Every bank needs at least seven batches even with unbounded pooling, or eleven with three inputs. Eleven batches require at least ten opportunities to react. Each local merge test keeps its two batches' combined price fixed. Moving bits between batches is allowed in the global bound. The 472 explicit rival pairs include all 32 freezes from the start. These checks address different interventions.

JSON bank 0 spent 4,581 bits. Seven unrestricted batches cost at least 4,841, eight at least 4,271. Ten three-input batches cost at least 4,767, eleven at least 4,579. JSON bank 4 repeats one class throughout. Every method spent 2,160 bits there. Even this trajectory needs all sixteen batches at that price because the observer must still detect any departure from repetition.

## Why the simple competitors work

For fan-in two, form a graph on N = k+d representatives and pending sites. Pair masks are edges and singleton masks mark vertices. A connected component with a cycle or mark costs at least its vertex count. An unmarked tree saves one. Unless one bipartition side contains at least two old vertices, the two sides are admissible disjoint classes and hit exactly the same edges. This includes an isolated vertex against novelty. Each saving therefore needs three vertices and two old ones. Paths of length two with distinct old endpoints and any remaining third vertex attain the bound, with singletons elsewhere.

    minimum = N - min(floor(k/2), floor(N/3))

The stronger registered method can also use m rows in a cycle, m >= 3. Assign one known unit column per row and a double column on each edge. Pending edges form a matching. If a class contains a pending edge, no disjoint class can light both its endpoints. Other pending edges touch neither, and one old column cannot cover both. With no pending edge, unit, edge and empty signatures differ. Several disjoint cycles can be replaced by one cycle with their combined size and at least as much matching capacity. The compiler tries every cycle size and pending count, then prices the residual graph exactly.

The registered early stop did not fire. The learned three-input library improved on the registered price locally at (k,d) = (4,1) and (5,0), three bits against four. Before any archive scoring we [froze one additional control](STENCIL_SHORT.md). Drop one old edge column from a triangle and keep the three unit columns. That simple extension matches the reply count of every one of the 27 learned three-input tiles by replacement. Larger cycles can do better. This explains how a local win failed to scale. The registered baseline remained unchanged.

## Frozen transfer and cost

The [archive audit](audit_stencil.py) took 16 distinct 256-byte fragments per family at offset 8,192 from Git 9280ea90a, selected by the preregistered path hash. Each family supplied 4,096 bytes to the grader. Every arm answered all 1,044,480 unordered pair questions correctly across the 32 banks. Bijective relabeling preserved the replies. Rebuilding from the transcript reproduced every mask digest. The independent depth checker reuses the sealed mask compiler and checks the fingerprints, replies, signed relations, rival continuations and suffix prices without consulting the archive or importing the forward bound.

| Method | Reply bits MD / JSON | Wires MD / JSON | Mask JSON bytes MD / JSON | Padded reply bytes MD / JSON |
|---|---|---|---|---|
| Learned | 77,786 / 71,272 | 198,246 / 174,328 | 755,133 / 673,050 | 9,813 / 9,000 |
| Individual | 138,016 / 122,800 | 138,016 / 122,800 | 694,112 / 621,056 | 17,252 / 15,350 |
| Optimal two-input | 94,420 / 85,166 | 181,612 / 160,434 | 762,375 / 678,989 | 11,883 / 10,725 |
| Registered cycles | 73,680 / 67,662 | 202,352 / 177,938 | 782,641 / 695,365 | 9,330 / 8,563 |
| Shortened control | 73,680 / 67,659 | 202,352 / 177,941 | 782,109 / 694,246 | 9,330 / 8,563 |

The gate required 16 bits saved in each family. The learner spent **4,106 and 3,610 extra**. Paired two-standard-error sensitivities on the totals are 115.63 and 537.66 bits, respectively. This is a finite census. The learner used fewer wires than registered cycles and more than the graph. Reversing the metric after scoring would invalidate the comparison.

Training with the exhaustive local check took about 1.38 s. Deployment over all banks took approximately 0.34, 0.37, 0.32, 0.31 and 0.30 s in table order. Loading and sealing included, 1.98 s preceded 5.85 s of audit. Total wall 7.83 s, CPU 8.91 s, peak process RSS 388,120 KiB. The original replay took 6.83 s plus 1.45 s for library verification. These timings are descriptive. Mask transport alone exceeds the raw payload. There is no general compression, wall-clock or neural learning claim.

## What survives

The fixed-program escape from gate 062 is closed here at the measured bit budget. The fixed **adaptive algorithm** escape is wide open. Better still, it wins. Any stronger invention claim must confront a compiler allowed to branch on all prior evidence, including recompilation from scratch. A change to the available physical operations would require a separate test. A known small alphabet, cross-time access to two past records, non-OR observations or a permitted error rate can also change the bound.

[Deployment](stencil.holo) · [Scored pairs](stencil_pairs.json) · [Programs and controls](stencil_programs.py). Run beside this report with the original Git objects available.

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error stencil.py check
"$python_bin" -B -W error stencil_programs.py
"$python_bin" -B -W error audit_stencil.py check
"$python_bin" -B -W error stencil_check.py
```
