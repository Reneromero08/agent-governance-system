# Reader 39 learns a cheaper comparison and when to change search direction

FRAME: bridge
CONSTRUCTION INPUTS: purchased history, opaque additions, candidate strategies and past stopping sites
VERIFICATION INPUTS: hidden stream labels, independent panel grades, measured charges and Lean
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices

**Keep the split. Use the switch selectively.** The [fixed split](panels39.holo)
cut work by 44.5% on the earlier Compass task. The [controller](sessions39.holo)
saved 12.1% over the best fixed method on the registered stream mixture.
Those are different comparisons. The controller lost to a fixed split
on the earlier task. A simpler rule of thumb matched almost all
its savings on streams.

The [protocol](protocol.md), training sources, [weights](reader39.holo)
and [fit](fit39.holo) were committed at `c29dde09e` before fresh grading.

## What changed inside a job

[Reader 38](../learning_to_distinguish/REPORT.md) sets one nonzero
symbol aside in a balanced row. It tests whether any nonempty selection
among the other positions adds to zero. Its register can contain
every such sum.

I supplied two copies of this register, the option to partition the
positions, 216 ways to compare the registers, and candidate scan orders.
The [search](learn39.py) tried the cuts on the 1,093 purchased examples.
Two comparisons survived. Rule 62 was cheaper than rule 66 on that
history, 47,138 versus 50,091. The recovered procedure does this.

1. Build the two sets of nonempty sums. Reject immediately if either
   contains zero.
2. Let T be the total of the left block. For each right sum y, test
   whether y + T is zero or belongs to the left set. Reject on a match.
3. If there is no match, accept the normalized nonempty remainder.

Why does adding the **whole** left block work? If a selection on the
left sums to x and the rest to b, then T = x + b. When y + x = 0,
the value y + T equals b. Conversely a match to b lets us cancel b.
Allowing the empty left remainder covers a selection of the whole left
block. This uses only addition and equality. No inverse operation is
provided.

[FormalGen](proof39.py) locked the statements and [Lean](Join.lean)
checked the split, both directions of the comparison, and the inherited
early exit and anchor argument. The theorem concerns normalized balanced
inputs with a nonzero anchor, identity, associativity, commutativity and
cancellation. The join adds a cancellation assumption to Reader 38.
All 13 declarations passed, with at most propositional extensionality
in their printed axiom lists. Weakening the equivalence failed the lock.
The proof covers the mathematical sets. Code, weight decoding, runtime
and bills have independent executable checks.

### Scaling the register

On one binary circuit every selection avoiding the anchor gives a
different sum. For m = n - 1 remaining positions the complete old set
has 2^m - 1 entries. A cut at k gives at most
2^k + 2^(m-k) - 2 entries across both sets. The selected one-job cut
uses k = ceil(m/2). This still grows exponentially.

| Occupied | Old full set | Measured split peak | Actual additions, one circuit | Actual additions, two |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 511 | 46 | 52 | 47 |
| 14 | 8,191 | 190 | 240 | 219 |
| 20 | 524,287 | 1,534 | 2,026 | 1,856 |
| 24 | 8,388,607 | 6,142 | 8,166 | 7,484 |
| 32 | 2,147,483,647 | 98,302 | 131,038 | 120,116 |
| 40 | 549,755,813,887 | 1,572,862 | 2,097,110 | 1,922,348 |

[Scale tests](scale39.py) used a single generated case per cell, with
scrambled bases and opaque handles. The two-circuit negatives deliberately
cross the cut. All 12 agreed with rank. The old full counts are exact
for the positive case, measured through 14 and calculated above 14.
Register entries exclude the operation cache, temporary storage and
handle dictionaries. They measure neither bytes nor elapsed speedup.

## What changed between jobs

The [one-job trees](learn39.py) of depths zero through two all selected
the same method, first in a 14-method pilot, then among 18. Paying to
[rerun a job](policy39.py) also selected a fixed method across 4,608
plans. I then added the last stopping site as feedback and allowed
the two lowest-cost practice routines to switch. The [table search](feedback39.py)
scored 150 of 2,048 contextual tables by changing one entry at a time.
It spent 180,319 on the practice prefixes versus 195,902 fixed.

Both routines fill the two sets from opposite ends in alternation.
Method 17 reserves the first symbol. Method 16 reserves the last.
Start in 17. From either method, switch on a rejection at the join.
From 17, also switch on a front-block rejection. Otherwise stay.
The one-bit active method is updated after a job. Weights stay fixed
throughout service.

[Metered work](operator39.py) counts slots, attempted additions, cache
misses, generated entries, explicit join lookups, decisions and changes
as in the protocol. The evaluator measures all rivals to compare bills.
The learned table sees only its current method and its actual stopping
site. A separate process ran the second halves live with only the selected
method, one carried bit and the frozen program.

| Frozen evaluation | Primary, 128 streams of 32 | Larger, 64 streams of 16 |
| --- | ---: | ---: |
| Reader 38 | 3,190,907 | 27,978,374 |
| Fixed one-job split | 428,517 | 673,309 |
| Best of 18 fixed across mixture | 386,689 | 557,910 |
| Controller disabled or trained paid replay | 402,130 | 557,910 |
| Best practice runner-up with reruns | 373,829 | 551,896 |
| Flip after any failure | 401,591 | 570,302 |
| Flip only at a failed join | 340,386 | 450,911 |
| Learned table including overhead | **339,802** | **449,910** |
| Free choice in hindsight per job | 283,335 | 371,783 |
| Savings over best fixed | 12.13% | 19.36% |
| 95% paired bootstrap interval | 8.90% to 15.13% | 13.77% to 23.52% |
| Stream wins / ties / losses | 49 / 0 / 79 | 34 / 0 / 30 |

All 18 routines agreed with independent rank or modular subset counts
on all 5,120 jobs. The primary result passed both registered criteria.
The [bootstrap](grade39.py) resamples streams within families and
reselects the best fixed method in each of 2,000 draws. At 2, 4, 8,
16 and 32 jobs, primary savings were 1.92%, 6.90%, 9.67%, 10.36%
and 12.13%. Larger-job savings through 16 were 5.15%, 15.97%,
19.45% and 19.36%. Prefixes share observations.

The advantage over flipping only at a failed join was 0.17% (interval
-0.33% to 0.78%) and 0.22% (-0.14% to 0.69%). Neither contrast
establishes an improvement. Of 1,229 primary switches, 447 paid for
the switch on the very next job and 782 lost work. For larger inputs
the counts were 117 and 130. This comparison charges the change and
holds the lookup common. Total controller costs were 5,197 and 1,207.
The largest single-stream losses against the aggregate fixed winner
were 785 on seed 3930410 and 808 on 3940103.

[Restart](resume39.holo) reproduced 192 of 192 suffix traces, costs and
end states. Carried versus reset cost 167,682 versus 169,097 on primary
suffixes and 223,886 versus 227,863 on larger ones. Both start after
the same paid halfway decision. The advantage of carrying one bit is small.

## Where the advantage comes from

The aggregate fixed winner was 16 on primary and 17 on larger jobs.
The following stronger diagnostic knows the family in advance and
chooses its best fixed method in hindsight.

| Family | Primary family best | Learned | Larger family best | Learned |
| --- | ---: | ---: | ---: | ---: |
| Whole | 50,359 | 50,855 | 112,862 | 112,982 |
| Scattered | 59,600 | 60,598 | 88,495 | 92,012 |
| Front | 31,766 | 34,656 | 18,276 | 24,585 |
| Back | 28,199 | 30,645 | 24,621 | 24,741 |
| Mixed | 54,298 | 56,535 | 82,665 | 83,246 |
| Drift at halfway | 50,458 | 33,017 | 48,483 | 19,872 |
| Clock | 26,870 | 28,125 | 12,688 | 13,202 |
| Noise | 43,925 | 45,371 | 77,659 | 79,270 |

Only drift beats the family-specific fixed winner in both suites.
In the primary aggregate comparison, back and drift saved 37,433 and
17,441 respectively. The other six cost an extra 7,987 between them.

### Same jobs, different orders

I added this [exploratory control](order39.py) after seeing the scores.
Each of 64 new bags contains 16 front and 16 back jobs. Reuse every
job and its measured outcomes in each ordering. The starting side is
randomized per bag. The frozen controller receives no ordering labels.
All 18 fixed totals stay unchanged. The best costs 203,274.

| Consecutive jobs from each side | Learned work | Savings vs fixed |
| --- | ---: | ---: |
| 1 | 264,411 | -30.08% |
| 2 | 208,411 | -2.53% |
| 4 | 167,057 | 17.82% |
| 8 | 147,597 | 27.39% |
| 16 | 136,260 | 32.97% |
| Random shuffle | 207,416 | -2.04% |

The simple join trigger matched all six totals. The experiment
isolates ordering on these bags. It does not establish a universal
threshold at four jobs. A controller that treats every failure as a
reason to reverse can chase the last job indefinitely.

## Returning to the earlier Compass task

[New panels](panels39.py) used the inherited proposal program on
indices 650 through 681 in each family. All procedures made zero
errors on 2,181 binary shifts, 2,341 graphs and 2,230 clocks, with
3,978 positives. Independent grades use rank, traversal or modular
counts. The complete pool and the early-class replay are separate.

| Method | All-row work | Actual additions | Verified score | Old call-only score |
| --- | ---: | ---: | ---: | ---: |
| Cached literal | 371,025 | 81,732 | 10,004 | 11,494 |
| Reader 38 | 366,674 | 88,309 | 10,072 | 11,490 |
| Fixed split | 203,511 | 32,321 | 10,197 | 11,657 |
| Interleaved from front, no controller | 206,531 | 32,853 | 10,199 | 11,659 |
| Learned controller | 213,823 | 32,408 | 10,147 | 11,652 |

Early-class scores sum future exclusions at 64, 256 and 1,024 units,
higher is better. Each panel starts with no known classes, goes shortest
first and skips known keys. Verified scores charge one per inspection,
the complete operator bill, controller changes and a separate literal
certificate for each new class. The fixed split beat the cached literal
on 57 panels and tied 39. All methods certify 676 classes without a cap.
The diagnostic old tariff charges inspections and new additions only.
The controller spent 5.07% more than the fixed split on full service.

## What the learner paid and what the engineer supplied

[Practice](discover39.py) spent 516,569 units on join discovery,
1,655,938 on the action matrix and 5,498,190 on measuring the practice
streams. This excludes scoring, development retries, old data,
compilation, verification and storage. The final tree fit counted
14,593,861 leaf and predicate evaluations, the replay search 8,847,360
row visits and the feedback searches 3,035,520. Those counts have
different units. The 46,887 saved on the primary suite alone cannot
repay even the practice stream measurements. A local replay took
32.6 seconds for fitting and writing and 52.6 seconds for both
stream suites, including interpreter startup. Times vary by host load.

The fitted choices are symbolic. I supplied the grammar, cuts,
interleaving, feedback channel, cost function, fitting procedures,
proof and [writer](reader39.py). The writer uses the inherited
EIGEN_BUDDY Jacobian on 896 writable parameters. The original encoding
needed rank 844 including 804 protected readings. Both tested phases
reached 832. Packing the full instruction into four bytes and fixing
the invariant header reduced the target to 824. Three pooled views
sufficed. All 39 previous programs and the new instruction decoded
after restart. All 896 writable values changed and rollback restored
the parent bytes. The learner did not invent the writer, decide to
edit these weights online or estimate their lifetime payback.

The next test should let the controller infer whether recent outcomes
predict the next one, with a priced option to ignore feedback. Freeze
before new permutations. Require a win against the single join trigger
and report how much it loses on alternation and on the old panels.

## Replay

Run `python -B run.py check` with the Lab Python, Lean 4.35.0 and managed
disk-backed Scratch. Use one thread for OpenBLAS, MKL and OpenMP to
match the stored numerical fit. [The replay](run.py) rebuilds training
and scoring in different processes and checks all eight packet hashes.

carrier: catalytic_tape
geometry: partitioned reachable sums and the persistence of an informative stopping site
tape-native loop: journal the parent, install compact instruction, read the policy and verify exact rollback
repro: python -B run.py check
hardware dependency: none
