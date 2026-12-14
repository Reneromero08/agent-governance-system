# The reader learns to build a question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface

[Plans and code](METHOD.md) were committed at `5d5050ee` before
the first paid evaluation. The [original evaluator](../../neon_compass_aids/blind_bridge_suite_v3/verify_suite_v3.py)
scored fresh sessions from the pinned population at `acb0ccef`.
Only the public interface, reference procedures and aggregate benchmark
were seen before transfer. Replaying [the result](paid.holo) matched
its bytes. All eight methods refused 6/6 impossible cases, issued zero
false certificates, stayed within budget and disturbed and restored
the borrowed tape in 36/36 sessions each.

| Policy | Solved of 30 | Pool purchases | Total of 264 |
| --- | ---: | ---: | ---: |
| Reference adaptive | 30 | 132 | 217 |
| Supplied fixed code with decoder | 3 | 159 | 231 |
| Inherited singleton planner | 20 | 156 | 241 |
| Balanced prefix in input order | 30 | 143 | 228 |
| Fourth instruction | 30 | 142 | 227 |
| Fourth instruction with permuted buttons | 30 | 144 | 229 |
| Literal implementation of the selected rule | 30 | 142 | 227 |
| Always allow composition | 30 | 142 | 227 |

All ten additional solves came from pooling. Both routing problems
already admitted successful trees with the primitive planner.
A simple balanced rule caught up. A literal copy made the same
decisions. The supplied fixed strategy uses a particular code and
some final reads depend on earlier replies. Its score establishes
no ceiling for arbitrary fixed designs.

## Which part was learned?

On a fresh device with a pair of active taps or none, the reader
checked primitive feasibility against a separate exact solver.
For six taps, four bits and 16 possibilities, no first pool works.
It would have to split 8 and 8. The zero branch has size
`1 + choose(6-k,2)` for a pool of size k. We added that capacity
check after the initial search encountered this obstruction.
All 63 nonempty proposals remain in [development](development.holo).

With seven taps and five bits a first singleton can still leave
that impossible six-tap problem. The selected procedure starts with
two taps, resolves all 22 possibilities and spends 100 probes across
them. [Lean](Capacity.lean) checked the capacity contradiction
given the binary child bounds and the explicit 22-row solution.
[FormalGen](prove_menu.py) fixed the statement and policy, rejected
a changed root and checked the tree against the learner's receipt.

The search compared 135 ways to grow and score queries on 36 new
devices. It chose to extend a prefix of distinct nonconstant tap
responses, smallest support first, using inherited split leverage
and stopping when the score ceases improving or hits cover half
the rows. The previous truth table 14 matched all four supplied
calibration readings for OR. The learned trigger opens composition
when the primitive planner misses a row. On development, failed
devices fell from 29 to 2 and unresolved rows from 281 to 10.
On 12 separate validation devices the counts fell from 6 to 0
and from 54 to 0. Neither the earlier 157 failures nor any Round 3
sessions trained this rule.

Search spent 2,764,512 counted column inspections, offers, extensions
and forecasts on the 135 development fits. On the full pool bank
the primitive plan took 10,920 operations. Including that plan, the
revision took 154,778 and the balanced comparison took 162,903.
These counts exclude training the writer and verifying the result.
The fourth edit used 512 Jacobian rows and only the 1,536 permitted
coefficients of the widened EIGEN_BUDDY. A fresh process decoded the
program from [the weights](reader4.holo), verified rollback and
[checked](retention.holo) all 1,325 archived and 192 earlier written
responses. Maximum drift was 6.67e-16 and 8.89e-16 or less respectively.

We supplied the actuator, sensor semantics, interpreter, scoring order,
truth-table tests and the conversion of public protocols to anonymous
tables. The learner selected and retained a useful question constructor.
The expensive inherited pricing and pruning instructions participate in
diagnosing the limit. The deployed split score does not require them.
No claim of unrestricted sensor invention or superiority to heuristics.

## Why the cost ranking reverses

A [separate simulator](whole_support.py) checked all 2,017 pool rows,
3,586 pointer rows and 649 level rows for three possible labels. Its
[receipt](support.holo) uses one label for billing. It represents
opaque terminal tokens by a fresh value and tests an invalid final
read separately on every row. The fourth instruction accepted no
decoy. The two routing totals were 14,101 and 2,513.

| Pool plan | Positive pairs solved | Purchases on pairs | Empty cost | Sum |
| --- | ---: | ---: | ---: | ---: |
| Singleton | 78/2,016 | 26,000 | 13 | 26,013 |
| Balanced | 2,016/2,016 | 24,362 | 11 | 24,373 |
| Revised | 2,016/2,016 | 24,400 | 11 | 24,411 |
| Reference | 2,016/2,016 | 26,859 | 1 | 26,860 |

The paid pool sample contained two empties. Compared with the
reference, the revision saved 10 purchases on its ten positives
and spent 20 extra on its two empties. If positive pairs are uniform,
the break-even empty probability is 2459/(2459 + 10 × 2016), about
10.87%. On the uniform census the balanced control also saves 38
purchases relative to the revision. Correctness by itself misses both
effects. Next ask whether a reader can inspect the price of its own
paths, propose a cheaper observation and predict its consequences
before making the change. Keep these sessions out of fitting.

Run `python -B run.py check` with the repository environment and
Lean 4.35. The same checks can be split into `run.py preflight`
and `paid_v3.py check` in separate processes.

carrier: catalytic_tape
geometry: successive partitions of all possible observation histories
tape-native loop: borrow nonzero bytes, XOR in the program and surviving classes, extract, reverse and verify SHA-256 restoration
repro: python -B run.py check
hardware dependency: none
