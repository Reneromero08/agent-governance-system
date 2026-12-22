# Preserving prior successes lost two future specialists

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_archive.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve complementary heuristics and recombine surviving computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic stopped shared search for compass-counterfactual/038

**STOP_LOCAL_TUNING.** Zero new solves by the registered shared archive.
One held-out comparison also falsified the assumption that equal practice
answers imply interchangeable search behavior.

[Protocol](ARCHIVE_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/038.plan.json)
· [Registry](../../../../_research/gates/compass-counterfactual/038.result.json)
· [Paired prices](archive_pairs.json) · [Full ledger](archive_ledger.json)

## What survived

The [selector](archive_beam.py) read the [037 training slate](search_choice.json).
It kept winner 37, then 0 and 8 to cover the remaining successes on
practice cases 18 and 10. Together these covered all 11 previously
attainable tasks. I included absolute correlation as a fourth strategy.
The learner restored those priorities from [archive.holo](archive.holo)
before seeing new examples. Each strategy could keep eight partial
computations per round. The next round could combine across strategies.
The experiment supplied that mechanism, the old exposure operator and
the ranking vocabulary. There was no weight update.

| Exact on all grading rows | Fork /16 | Chain /16 |
|---|---:|---:|
| Shared archive | 4 | 0 |
| Forbid directly disjoint nominations | 6 | 0 |
| Winner plus correlation | 5 | 0 |
| Top three plus correlation | 4 | 0 |
| Random three plus correlation | 4 | 0 |
| Absolute error plus correlation | 7 | 0 |
| Absolute correlation alone | 7 | 2 |
| Retrospective union of 42 independent searches | 7 | 4 |
| Corner interpolation | 0 | 0 |

The union gives each rule a full independent budget and a perfect
choice after grading. Even one correlation search beat live in both
families. Reversing inputs preserved every live program. The eligibility
flag is false because neither family contains the required mixed rescue.

All four live successes (fork 4, 5, 6 and 9, zero-based) also succeeded
with direct mixing disabled. None had a disjoint pair in its returned
tree. The cut gained fork 7 and 15. Blocking pairs changes which other
candidates get to compete. These data do not establish a universal cost
of mixing. Chain 0 did contain a cross-rule pair and fit every calibration
row. It failed 39 grid and 28 random rows despite passing all three image
streams. The [sealed trees](archive_programs.json) precede grading.

## What the scores obscured

These are post-score observations, excluded from gate credit.

* Rule 17 solved six training cases, all covered by winner 37. Only
  rule 17 solved chain 2 among all 42 individual searches.
* Rules 9 and 25 returned identical programs or identical failures on
  all 20 practice cases. Both solved 2, 5, 12, 16, 17 and 18. Both
  had summed best error 9574. Their work counts differed. Only rule 25
  solved chain 8 among the 42. Rule 9 solved no new task.
* Other arms exceeded the standalone union **on particular cases**.
  Fork 3 was solved by the two hand heuristics together and by the
  top-three mixture. Fork 7 was solved only by the cut. Neither is a
  live rescue. A width or ranking change can enable a solution even
  with direct cross-pair construction blocked.

The source code makes the 9/25 distinction concrete. For normalized
candidate outputs let u be the mean, m the second moment, e normalized
absolute error, l the fraction below target and s expanded size / 256.
The [priority interpreter](search_policy.py) minimizes

    rule  9   max((u − m) e l, |u|) = u
    rule 25   max(m, s)

The equality follows from 0 ≤ m ≤ u and 0 ≤ e,l ≤ 1. Equal-size
one-operation candidates with two-row outputs [0,204] and [127,127]
reverse order. Rule 9 scores them 0.400 and 0.498. Rule 25 scores them
0.320 and 0.248. The same past solutions can hide opposing preferences
over unfinished work. This example does not prove which preference
caused the chain 8 win. A future representation of memory could preserve
disagreements about intermediate choices before the next task is known.
This is a hypothesis, with no follow-up trial here.

## Cost and verification

| Arm | Fork vector subtractions | Chain vector subtractions | Fork priority scores | Chain priority scores |
|---|---:|---:|---:|---:|
| Live | 590,562 | 665,308 | 343,620 | 408,424 |
| Cut | 293,762 | 359,611 | 165,992 | 221,460 |
| Correlation | 633,661 | 804,013 | 95,991 | 129,762 |
| Oracle sum | 29,616,216 | 29,328,747 | 4,719,260 | 4,689,772 |

Each vector used 160 rows. Live priorities have 10, 1 and 10 tree nodes
plus the fixed Pearson routine. The four passes share an active limit
of 32 nonleaves. Duplicate nominations can reduce occupancy. Each search
has the same upper limits, with different actual work. The cut excluded
30,822 and 40,042 ordered pair attempts. The new packet cost 1,641 bytes.
Archive bytes count the new serialized packet only. The resident slate,
common library, temporary candidate arrays, trees and Python runtime are
outside that field. Prior costs are in [036](feedback.md) and
[037](search_rule.md). Each family had 2,560 calibration and 34,484,688
grading rows. Cases share a grammar and image streams. The first census
used 34.31 CPU seconds for setup and search, 47.27 total CPU seconds,
48.25 elapsed seconds and 420,704 KiB peak RSS.

Preregistered in `19475b0c8`, implementation frozen at `b44b0cd9b`.
Independent program execution checked all blind predictions, active
interventions and margins. Replay reproduced the packet and all three
JSON files. From this directory run

```sh
../../../../../../.venv-linux/bin/python -B -W error verify_archive.py
../../../../../../.venv-linux/bin/python -B -W error audit_archive.py check
```
